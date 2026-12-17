"""Local web server. One song is processed at a time."""
import fcntl
import json
import logging
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import audio, fine, lyrics, sources

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
KEEP_SONGS = 10
TIMED = 2       # raise this when word timing improves, so saved songs are timed again
KEYED = 3       # raise this when key finding improves, so saved songs are checked again
GONE = "That song isn't loaded any more. Paste the link again."
log = logging.getLogger("backing-track")

if not shutil.which("ffmpeg"):
    raise SystemExit("ffmpeg is missing. Install it with: brew install ffmpeg")

jobs: dict[str, dict] = {}                 # video id -> what the page shows
stops: dict[str, threading.Event] = {}     # video id -> set to abandon that job
tabs: dict[str, set[str]] = {}             # video id -> browser tabs waiting for that job
wanted: dict[str, int] = {}                # video id -> latest key change asked for
jobs_lock = threading.Lock()
render_lock = threading.Lock()
words_lock = threading.Lock()
worker = ThreadPoolExecutor(max_workers=1)
closing = threading.Event()


class Cancelled(Exception):
    pass


@asynccontextmanager
async def lifespan(_):
    closing.clear()
    with open(DATA.parent / ".running.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _clear_unfinished()
            worker.submit(_recheck_keys)
        except BlockingIOError:
            pass  # another copy is running, and unfinished songs may be its work
        yield
    closing.set()
    for stop in list(stops.values()):  # so Ctrl-C doesn't wait for a whole song
        stop.set()
    worker.shutdown(wait=False, cancel_futures=True)


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
# The server only listens on this computer. ts.net names reach it through Tailscale's private network.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "*.ts.net"])


class Link(BaseModel):
    url: str = Field(max_length=2000)


class Song(BaseModel):
    video_id: str = Field(pattern=r"^[A-Za-z0-9_-]{11}$")
    tab: str = Field("", max_length=40)


class Version(BaseModel):
    shift: int = Field(ge=-6, le=6)


class LyricsFor(BaseModel):
    title: str = Field("", max_length=300)   # known when the link came from Spotify
    artist: str = Field("", max_length=300)
    search: str = Field("", max_length=300)  # typed by the user


@app.exception_handler(sources.SourceError)
def source_error(_, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.post("/api/lookup")
def lookup(link: Link):
    kind, ident = sources.parse_link(link.url)
    if kind == "youtube":
        if saved := _saved(ident):
            return {"kind": kind, "videos": [saved["video"]]}
        return {"kind": kind, "videos": [sources.youtube_video(ident)]}
    track = sources.spotify_track(ident)
    return {"kind": kind, "track": track, "videos": sources.youtube_matches(track)}


# --- processing -----------------------------------------------------------

def _saved(video_id: str) -> dict | None:
    """Details of a finished song, or None. Also marks it as recently used."""
    meta = DATA / video_id / "meta.json"
    if not (meta.parent / "voice.flac").exists():
        return None  # saved before words were timed, so it needs processing again
    try:
        saved = json.loads(meta.read_text())
        meta.touch()
        return saved
    except (FileNotFoundError, ValueError):
        return None


@app.post("/api/songs")
def start(song: Song):
    vid = song.video_id
    with jobs_lock:
        if saved := _saved(vid):
            jobs[vid] = {"stage": "ready", **saved}
        elif jobs.get(vid, {}).get("stage") in (None, "failed", "ready"):
            # "ready" without saved files means they were deleted: do it again.
            behind = any(j["stage"] not in ("ready", "failed") for v, j in jobs.items() if v != vid)
            jobs[vid] = {"stage": "waiting", "behind": behind}
            stops[vid] = threading.Event()
            tabs[vid] = set()
            worker.submit(_process, vid, stops[vid])
        tabs.setdefault(vid, set()).add(song.tab)
        return jobs[vid]


@app.get("/api/songs/{video_id}")
def status(video_id: str):
    if job := jobs.get(video_id):
        return job
    raise HTTPException(404, GONE)


@app.delete("/api/songs/{video_id}")
def cancel(video_id: str, tab: str = ""):
    """Abandon a song still being processed, unless another tab wants it. Finished songs stay."""
    with jobs_lock:
        tabs.get(video_id, set()).discard(tab)
        if not tabs.get(video_id) and jobs.get(video_id, {}).get("stage") not in (None, "ready", "failed"):
            stops.pop(video_id).set()
            jobs.pop(video_id)
    return {}


def _process(vid: str, stop: threading.Event):
    folder = DATA / vid

    def report(job):
        with jobs_lock:
            if stop.is_set():
                raise Cancelled
            jobs[vid] = job

    def progress(stage):
        return lambda p: report({"stage": stage, "progress": p})

    try:
        progress("downloading")(0)
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        video, src = sources.download(vid, folder, progress("downloading"))
        progress("separating")(0)
        wav = folder / "source_decoded.wav"
        stems = audio.separate(audio.decode(src, wav), progress("separating"))
        report({"stage": "key"})
        key = audio.detect_key(stems["bass"] + stems["other"] + stems["vocals"])
        audio.save_stems(stems, folder)
        src.unlink(missing_ok=True)
        wav.unlink(missing_ok=True)
        meta = {"video": video, "key": key, "keyed": KEYED}
        (folder / "meta.json").write_text(json.dumps(meta))
        report({"stage": "ready", **meta})
        _evict(keep=vid)
    except Exception as e:
        if stop.is_set():
            shutil.rmtree(folder, ignore_errors=True)
            return
        log.exception("processing %s failed", vid)
        shutil.rmtree(folder, ignore_errors=True)
        known = isinstance(e, (sources.SourceError, audio.AudioError))
        with jobs_lock:
            if not stop.is_set():
                jobs[vid] = {"stage": "failed", "error": str(e) if known else
                             "Something broke while processing this song. Try again."}


def _clear_unfinished():
    """Remove songs a crash or shutdown left half done. Runs before any job starts."""
    for folder in DATA.glob("*"):
        if sources.VIDEO_ID.fullmatch(folder.name) and not (folder / "meta.json").exists():
            shutil.rmtree(folder, ignore_errors=True)


def _recheck_keys():
    """Find the key again for songs saved before key finding improved."""
    for meta in DATA.glob("*/meta.json"):
        if closing.is_set():
            return
        try:
            saved = json.loads(meta.read_text())
            if saved.get("keyed") == KEYED:
                continue
            saved |= {"key": audio.detect_key(audio.load_pitched(meta.parent)), "keyed": KEYED}
            used = meta.stat()
            _write(meta, saved)
            os.utime(meta, (used.st_atime, used.st_mtime))   # still counts as last used when it was
        except Exception:   # the song stays as it was
            log.exception("checking the key of %s again failed", meta.parent.name)


def _evict(keep: str):
    """Keep the most recently used songs on disk and drop the rest."""
    metas = sorted(DATA.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for meta in metas[KEEP_SONGS:]:
        if meta.parent.name != keep:
            with render_lock:
                shutil.rmtree(meta.parent, ignore_errors=True)
            with jobs_lock:
                jobs.pop(meta.parent.name, None)


def _write(path: Path, data: dict):
    """Swap the file in whole, so nobody reads half of it."""
    part = path.with_name(f"part_{threading.get_ident()}_{path.name}")
    part.write_text(json.dumps(data))
    part.replace(path)


@app.post("/api/songs/{video_id}/lyrics")
def song_lyrics(video_id: str, ask: LyricsFor):
    """Timed lyrics, saved with the song. A typed search replaces what was saved."""
    if not sources.VIDEO_ID.fullmatch(video_id) or not (saved := _saved(video_id)):
        raise HTTPException(404, GONE)
    cache = DATA / video_id / "lyrics.json"
    if not ask.search and cache.exists():
        found = json.loads(cache.read_text())
        if found.get("timed") != TIMED:
            found.pop("timed", None)   # the page shows these words, and asks for better times
        return found
    found = lyrics.find(saved["video"], ask.title, ask.artist, ask.search.strip())
    _write(cache, found)
    return found


@app.post("/api/songs/{video_id}/words")
def song_words(video_id: str):
    """The saved lyrics with a time for each word. Usually takes 15 to 30 seconds the first time."""
    if not sources.VIDEO_ID.fullmatch(video_id) or not _saved(video_id):
        raise HTTPException(404, GONE)
    folder = DATA / video_id
    cache = folder / "lyrics.json"
    if not cache.exists():
        raise HTTPException(404, "Find the lyrics first.")
    with words_lock:  # a second tab waits here, then finds the work done
        before = cache.read_text()
        found = json.loads(before)
        if found.get("timed") == TIMED:
            return found
        voice = audio.load(folder / "voice.flac")[0]
        timed, exact = fine.align(voice, found["lines"])
        for line, its_words in zip(found["lines"], timed):
            line["words"] = its_words
        found.pop("timed", None)
        if exact:     # otherwise the page shows these and asks again next time
            found["timed"] = TIMED
        # Don't overwrite lyrics the user switched to in the meantime.
        if cache.exists() and cache.read_text() == before:
            _write(cache, found)
    return found


# --- versions in other keys -----------------------------------------------

def _version(video_id: str, shift: int) -> tuple[dict, Path]:
    if not sources.VIDEO_ID.fullmatch(video_id) or not (saved := _saved(video_id)):
        raise HTTPException(404, GONE)
    return saved, DATA / video_id / f"shift_{shift:+d}.flac"


@app.post("/api/songs/{video_id}/versions")
def make_version(video_id: str, version: Version):
    """Make the song in another key, unless a newer key change has replaced this one."""
    _version(video_id, version.shift)
    wanted[video_id] = version.shift
    with render_lock:
        _, flac = _version(video_id, version.shift)
        m4a = flac.with_suffix(".m4a")
        if not (flac.exists() and m4a.exists()):
            if wanted[video_id] != version.shift:
                raise HTTPException(409, "Replaced by a newer key change.")
            if not flac.exists():
                audio.render(flac.parent, version.shift, flac)
            audio.encode_m4a(flac, m4a)
    return {}


@app.get("/api/songs/{video_id}/audio")
def song_audio(video_id: str, shift: int = 0, key: str = "", download: bool = False):
    saved, flac = _version(video_id, shift)
    m4a = flac.with_suffix(".m4a")
    if not (flac if download else m4a).exists():
        raise HTTPException(404, GONE)
    if not download:
        return FileResponse(m4a, media_type="audio/mp4")
    mp3 = flac.with_suffix(".mp3")
    with render_lock:
        if not mp3.exists():
            audio.encode_mp3(flac, mp3)
    label = key if re.fullmatch(r"[A-G]#? (major|minor)", key) else f"{shift:+d} semitones"
    title = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", saved["video"]["title"]).strip()[:120]
    return FileResponse(mp3, media_type="audio/mpeg", filename=f"{title} - backing track ({label}).mp3")
