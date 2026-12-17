"""Turn a pasted YouTube or Spotify link into a YouTube video we can fetch.

Spotify streams are DRM-protected, so a Spotify link only tells us which song
it is (title, artist, length). The audio always comes from YouTube.
"""
import copy
import json
import re
import time
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

import httpx
import yt_dlp

MAX_SECONDS = 12 * 60
VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
TRACK_ID = re.compile(r"[A-Za-z0-9]{22}")
SPOTIFY_SHORT_HOSTS = {"spotify.link", "spotify.app.link"}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


class SourceError(Exception):
    """Message is safe to show to the user."""


def parse_link(text: str) -> tuple[str, str]:
    """Return ("youtube", video_id) or ("spotify", track_id)."""
    text = text.strip()
    if m := re.fullmatch(r"spotify:track:([A-Za-z0-9]{22})", text):
        return "spotify", m[1]
    try:
        url = urlparse(text if "://" in text else f"https://{text}")
        host = (url.hostname or "").lower()
    except ValueError:
        raise SourceError("That isn't a link. Paste a YouTube or Spotify song link.")
    parts = [p for p in url.path.split("/") if p]

    if host == "youtu.be" or host in YOUTUBE_HOSTS:
        if host == "youtu.be":
            vid = parts[0] if parts else ""
        elif parts[:1] == ["watch"]:
            vid = parse_qs(url.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
            vid = parts[1]
        else:
            vid = ""
        if VIDEO_ID.fullmatch(vid):
            return "youtube", vid
        raise SourceError("That YouTube link doesn't point to a video. Open the song and copy its link.")

    if host == "open.spotify.com":
        if parts and parts[0].startswith("intl-"):
            parts = parts[1:]
        if len(parts) >= 2 and parts[0] == "track" and TRACK_ID.fullmatch(parts[1]):
            return "spotify", parts[1]
        raise SourceError("That Spotify link isn't a single song. Open the song and copy its link.")

    if host in SPOTIFY_SHORT_HOSTS and len(parts) == 1 and re.fullmatch(r"[A-Za-z0-9_-]{4,40}", parts[0]):
        return "spotify", _expand_spotify(f"https://{host}/{parts[0]}")

    raise SourceError("Only YouTube and Spotify song links work here.")


def _expand_spotify(url: str) -> str:
    """Follow a Spotify share link to its track id, never leaving Spotify's own hosts."""
    try:
        for _ in range(5):
            r = httpx.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            url = urljoin(url, r.headers.get("location", ""))
            if m := re.search(r"open\.spotify\.com/(?:intl-[a-z-]+/)?track/([A-Za-z0-9]{22})", url if r.is_redirect else r.text):
                return m[1]
            if not r.is_redirect or urlparse(url).scheme != "https" or urlparse(url).hostname not in SPOTIFY_SHORT_HOSTS:
                break
    except (httpx.HTTPError, httpx.InvalidURL):
        pass
    raise SourceError("Couldn't open that Spotify share link. Open it in your browser, then copy the address from there.")


def spotify_track(track_id: str) -> dict:
    """Title, artist and length from Spotify's public embed page (no login)."""
    try:
        r = httpx.get(f"https://open.spotify.com/embed/track/{track_id}", timeout=15,
                      headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        blob = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S)
        entity = json.loads(blob[1])["props"]["pageProps"]["state"]["data"]["entity"]
        return {
            "title": entity["name"],
            "artist": ", ".join(a["name"] for a in entity.get("artists", [])),
            "duration": round(entity["duration"] / 1000),
        }
    except (httpx.HTTPError, TypeError, KeyError, ValueError):
        raise SourceError("Couldn't read that song from Spotify. Try the YouTube link instead.")


def _ydl(**opts):
    return yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noprogress": True,
                             "noplaylist": True, "socket_timeout": 20, "retries": 3,
                             "format": "bestaudio/best", **opts})


def _friendly(err: Exception) -> SourceError:
    msg = str(err).lower()
    if "not a bot" in msg or "sign in" in msg:
        return SourceError("YouTube wants a sign-in for this video, so it can't be used. Try another version.")
    if "unavailable" in msg or "private" in msg or "removed" in msg:
        return SourceError("YouTube says this video isn't available. Try another version.")
    return SourceError("YouTube wouldn't hand over this video. Try again, or try another version.")


def _check_length(info: dict):
    if info.get("is_live") or info.get("live_status") in {"is_live", "is_upcoming"}:
        raise SourceError("Live streams don't work. Use a finished recording.")
    if not info.get("duration"):
        raise SourceError("YouTube didn't give a length for this video, so it can't be used.")
    if info["duration"] > MAX_SECONDS:
        raise SourceError(f"That video is over {MAX_SECONDS // 60} minutes. Use a single song.")


def _summary(info: dict) -> dict:
    return {
        "id": info["id"],
        "title": info.get("title") or "Untitled",
        "channel": info.get("channel") or info.get("uploader") or "",
        "duration": int(info.get("duration") or 0),
    }


_recent: dict[str, tuple[float, dict]] = {}  # lookups are slow, so the download reuses them


def _video_info(video_id: str) -> dict:
    for vid, (when, _) in list(_recent.items()):
        if time.time() - when > 600:
            _recent.pop(vid, None)
    if video_id not in _recent:
        with _ydl() as y:
            info = y.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        _check_length(info)
        _recent[video_id] = (time.time(), info)
    return copy.deepcopy(_recent[video_id][1])


def youtube_video(video_id: str) -> dict:
    try:
        return _summary(_video_info(video_id))
    except yt_dlp.utils.DownloadError as e:
        raise _friendly(e) from e


def youtube_matches(track: dict, limit: int = 4) -> list[dict]:
    """YouTube versions of a Spotify track; same-length ones come first."""
    try:
        with _ydl(extract_flat=True) as y:
            found = y.extract_info(f"ytsearch10:{track['artist']} {track['title']} audio", download=False)
    except yt_dlp.utils.DownloadError as e:
        raise _friendly(e) from e
    out = []
    for e in found.get("entries") or []:
        if e and VIDEO_ID.fullmatch(e.get("id", "")) and 0 < (e.get("duration") or 0) <= MAX_SECONDS:
            s = _summary(e)
            s["same_length"] = abs(s["duration"] - track["duration"]) <= 3
            out.append(s)
    if not out:
        raise SourceError("Couldn't find that song on YouTube. Try pasting a YouTube link.")
    out.sort(key=lambda s: not s["same_length"])
    return out[:limit]


def download(video_id: str, folder: Path, on_progress) -> tuple[dict, Path]:
    def hook(d):
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if d["status"] == "downloading" and total:
            on_progress(min(d["downloaded_bytes"] / total, 1.0))

    try:
        info = _video_info(video_id)
        with _ydl(outtmpl=str(folder / "source.%(ext)s"), progress_hooks=[hook]) as y:
            info = y.process_ie_result(info, download=True)
        return _summary(info), Path(info["requested_downloads"][0]["filepath"])
    except yt_dlp.utils.DownloadError as e:
        _recent.pop(video_id, None)  # links inside it may have expired
        raise _friendly(e) from e
