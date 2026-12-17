"""Timed lyrics from lrclib.net, a free community database.

It is sent the song's title and artist (for YouTube links, taken from the video's
title and channel) or what the user types. Lyrics come back with a time per line.
"""
import re
import unicodedata

import httpx

from .sources import SourceError

URL = "https://lrclib.net/api/search"
STAMP = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
NOISE = re.compile(
    r"[(\[【][^)\]】]*\b(official|video|audio|lyrics?|visuali[sz]er|hd|hq|4k|mv|m/v|remaster(ed)?|"
    r"creative commons|no ?copyright|karaoke|explicit|clean|music)\b[^)\]】]*[)\]】]", re.I)


# The same kind of wording outside brackets, only dropped from searches.
LABEL = re.compile(
    r"\b(full (video|audio)( song)?|full song|(official )?(music|lyric(al|s)?) video|official (video|audio|mv|m/v)|"
    r"with lyrics|lyrical|lyrics|video song|title (track|song)|m/?v|hd|4k)\b", re.I)
BRACKETS = re.compile(r"[(\[【].*?[)\]】]")
SPLIT = re.compile(r"\s*(?:[|｜•]|//| [-–—] )\s*")
GUEST = re.compile(r"\s*[(\[]?\b(?:feat|ft|featuring)\b\.?.*", re.I)
SMALL = {"the", "a", "an", "and", "of", "with", "feat", "ft", "official", "music", "records", "band"}
NOT_SUNG = {"instrumental", "karaoke", "tribute", "cover"}


def parse(text: str) -> list[dict]:
    """LRC text -> [{"t": seconds, "text": line}], in time order. Empty text means a break."""
    early = re.search(r"\[offset:\s*([+-]?\d{1,6})\s*\]", text, re.I)
    early = int(early[1]) / 1000 if early else 0
    out = {}
    for row in text.splitlines()[:2000]:
        stamps = STAMP.findall(row)
        words = re.sub(r"<\d+:\d+(?:\.\d+)?>", "", STAMP.sub("", row)).strip()[:300]
        for m, s in stamps:
            at = round(max(0.0, int(m) * 60 + float(s.replace(":", ".")) - early), 2)
            # Two lines at one time are usually the words and their translation.
            out[at] = f"{out[at]}\n{words}" if out.get(at) and words else out.get(at) or words
    return [{"t": t, "text": out[t]} for t in sorted(out)]


def _words(text: str) -> set[str]:
    """Lower-case words in any script, without accents or punctuation."""
    text = unicodedata.normalize("NFKD", text.replace("'", "").replace("’", ""))
    return set(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c)).casefold()))


class _Known:
    """What we know about the song, for checking whether a result is about it."""

    def __init__(self, text: str):
        self.words, self.run = _words(text), "".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKD", text).casefold()))

    def share(self, words: set[str]) -> float:
        """How much of `words` we know. Scripts without spaces are looked up inside the text."""
        return sum(w in self.words or (not w.isascii() and w in self.run) for w in words) / max(1, len(words))


def _same_title(name: str, known: _Known) -> bool:
    name = NOISE.sub(" ", name)
    versions = [name, BRACKETS.sub(" ", name)]   # with and without "(...)"
    return any(_words(v) and known.share(_words(v)) >= 0.75 for v in versions)


def _same_artist(artist: str, known: _Known) -> bool:
    """Any one of the credited artists, in full, ignoring words like "the"."""
    for who in re.split(r"[,&;/+]| and | x | feat\.? | ft\.? ", artist, flags=re.I):
        words = _words(who) - SMALL or _words(who)
        if words and known.share(words) == 1:
            return True
    return not _words(artist)


def queries(video: dict) -> list[str]:
    """Searches to try, from exact to loose. Long video titles find nothing if sent whole."""
    channel = re.sub(r"( - Topic|VEVO)$", "", video["channel"]).strip()
    title = re.sub(r"\s+", " ", NOISE.sub(" ", video["title"])).strip()
    parts = [GUEST.sub("", LABEL.sub(" ", BRACKETS.sub(" ", x))) for x in SPLIT.split(title)]
    parts = [x for x in (re.sub(r"[\"“”'‘’「」]|\s+", " ", x).strip() for x in parts) if x]
    out = [" ".join(parts[:2])] if len(parts) > 1 else []
    if parts:
        out += [f"{channel} {parts[0]}", parts[0]]
        out += [parts[1]] if len(parts) > 1 else []
    return list(dict.fromkeys(re.sub(r"\s+", " ", q).strip() for q in out if q.strip()))


def _search(**params) -> list[dict]:
    try:
        r = httpx.get(URL, params=params, timeout=15, headers={"User-Agent": "backing-track/1.0"})
        r.raise_for_status()
        found = r.json()
    except (httpx.HTTPError, ValueError):
        raise SourceError("Couldn't reach the lyrics service. Check your connection and try again.")
    return found if isinstance(found, list) else []


def pick(results: list[dict], seconds: int, about: str, title: str, typed: bool = False) -> dict | None:
    """The best result with timed lyrics that really is this song.

    `about` is everything known about the song; `title` is the part that names it.
    For a typed search both are what the user typed, and most of it must appear.
    """
    known, best = _Known(about), None
    for r in results:
        name, artist = r.get("trackName") or "", r.get("artistName") or ""
        lines = parse(r.get("syncedLyrics") or "")
        if sum(bool(x["text"]) for x in lines) < 3:
            continue
        result = _Known(f"{name} {artist} {r.get('albumName') or ''}")
        missing = 1 - result.share(_words(title) - SMALL)
        if missing > 0.34 if typed else not (_same_title(name, known) and _same_artist(artist, known)):
            continue
        gap = abs((r.get("duration") or 0) - seconds)
        odd = bool((_words(f"{name} {artist}") & NOT_SUNG) - known.words)
        rank = (odd, round(missing, 2), gap > 2, round(gap), -len(lines))
        if best is None or rank < best[0]:
            best = (rank, {"id": r.get("id"), "track": name, "artist": artist, "gap": gap, "lines": lines})
    return best[1] if best else None


def find(video: dict, title: str, artist: str, search: str) -> dict:
    """`title` and `artist` are known when the link came from Spotify."""
    if search:
        hit = pick(_search(q=search), video["duration"], search, search, typed=True)
    else:
        about = f"{video['title']} {video['channel']} {title} {artist}"
        name = title or NOISE.sub(" ", video["title"])
        tries = [{"track_name": title, "artist_name": artist}] if title and artist else []
        hit = None
        for params in tries + [{"q": q} for q in queries(video)]:
            got = pick(_search(**params), video["duration"], about, name)
            if got and (hit is None or got["gap"] < hit["gap"]):
                hit = got
            if hit and hit["gap"] <= 3:
                break
    if not hit:
        raise SourceError("No timed lyrics found for this song.")
    return {"id": hit["id"], "track": hit["track"], "artist": hit["artist"], "lines": hit["lines"],
            "unsure": hit["gap"] > 3}
