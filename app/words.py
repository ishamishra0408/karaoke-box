"""Work out when each word is sung, by matching known lyrics to the isolated vocals.

The speech model isn't asked what the words are (the lyrics already say), only
when each one happens. Lines are handled in groups of up to 25 seconds.
"""
import threading
import unicodedata

import numpy as np

RATE = 16000
MODEL = "small"
STEP = RATE // 100
SPAN = 25.0      # seconds of audio per group; the model hears at most 30
LEAD = 1.0       # listen a little before a line's listed time, as it may be early
EARLY = 0.6      # listed line times are this close to the real start
ENOUGH = 2 / 3   # share of lines that must match before any word times are used
TRUST = 2.0      # a word this far outside its line's slot is a bad match

_model = None
_lock = threading.Lock()


def _load():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        options = {"device": "cpu", "compute_type": "int8", "cpu_threads": 4}
        try:
            _model = WhisperModel(MODEL, local_files_only=True, **options)
        except Exception:  # not downloaded yet (about 460 MB, once)
            _model = WhisperModel(MODEL, **options)
    return _model


def _groups(lines: list[dict], length: float) -> list[tuple[float, float, list[int]]]:
    """Split sung lines into (start, end, line numbers), each short enough for the model."""
    # A line with a translation under it can't be matched; it stays whole.
    sung = [i for i, x in enumerate(lines) if x["text"] and "\n" not in x["text"] and x["t"] < length]
    out = []
    for i in sung:
        # A line ends where the next entry starts, but nobody sings one line for over 12 s.
        after = lines[i + 1]["t"] if i + 1 < len(lines) else length
        end = min(after, lines[i]["t"] + 12, length)
        if out and end - out[-1][0] <= SPAN and lines[i]["t"] - out[-1][1] < 4:
            out[-1] = (out[-1][0], end, out[-1][2] + [i])
        else:
            out.append((lines[i]["t"], end, [i]))
    return out


def _loud(voice: np.ndarray) -> np.ndarray:
    """True for each 10 ms step with singing in it."""
    n = len(voice) // STEP
    level = np.sqrt((voice[: n * STEP].reshape(n, STEP) ** 2).mean(1))
    level = np.convolve(level, np.ones(5) / 5, "same")
    return level > 0.1 * np.percentile(level, 95)


def _real_time(kept: np.ndarray, start: float, end: float) -> float:
    """Turn a time in the pause-free clip back into seconds of the song."""
    a = min(int(round(start * 100)), kept.size - 1)
    word = kept[a : max(a + 1, int(end * 100))]
    jump = np.flatnonzero(np.diff(word) > 1)
    # A word that straddles a removed pause starts after it, unless most of it came before.
    if jump.size and word.size - jump[0] - 1 >= (jump[0] + 1) / 2:
        return float(word[jump[0] + 1]) / 100
    return float(word[0]) / 100


def _first_word(words: list[list], listed: float, onsets: np.ndarray):
    """First words tend to be placed early. Use the voice coming in near the line's listed time."""
    if words[0][0] >= listed - EARLY:
        return
    limit = min(listed + EARLY, words[1][0] - 0.05 if len(words) > 1 else np.inf)
    near = onsets[(onsets >= listed - EARLY) & (onsets <= limit)]
    words[0][0] = round(float(near[np.abs(near - listed).argmin()] if near.size else min(listed, limit)), 2)


def _tidy(pieces: list[tuple[float, str]]) -> list[list]:
    """Join loose punctuation to the word it belongs to."""
    out = []
    for at, text in pieces:
        mark = all(unicodedata.category(c)[0] in "PZS" for c in text)
        if out and ((mark and not text.startswith(" ")) or out[-1][2]):
            out[-1][1] += text
            out[-1][2] = out[-1][2] and mark   # an opening quote or bracket waits for its word
        else:
            out.append([at, text, mark])
    return [[round(at, 2), text] for at, text, _ in out]


def align(voice: np.ndarray, lines: list[dict]) -> list[list | None]:
    """For each line: [[start, word], ...], or None where there is no good match.

    When too few lines match, the lyrics or their times are wrong for this
    recording, and the ones that did match are luck. Then every line is None.
    """
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    found = [None] * len(lines)
    groups = _groups(lines, len(voice) / RATE)
    loud = _loud(voice)
    if not groups or not loud.any():
        return found
    steps = voice[: loud.size * STEP].reshape(-1, STEP)
    singing = np.convolve(loud, np.ones(17), "same") > 0   # keep a little either side
    onsets = np.flatnonzero(np.diff(loud.astype(int)) == 1) / 100

    with _lock:
        model = _load()
        fullest = max(groups, key=lambda g: len(g[2]))
        sample = voice[int(fullest[0] * RATE) : int(fullest[1] * RATE)]
        language = model.detect_language(sample)[0]
        tok = Tokenizer(model.hf_tokenizer, True, task="transcribe", language=language)

        for start, end, members in groups:
            # Pauses confuse the matching, so the model only hears the sung parts.
            lo = max(0, int((start - LEAD) * 100))
            kept = lo + np.flatnonzero(singing[lo : int((end + 0.5) * 100)])
            per_line = [tok.encode(" " + lines[i]["text"]) for i in members]
            tokens = [t for line in per_line for t in line]
            if kept.size < 20 or not tokens or len(tokens) > 400:
                continue
            feats = model.feature_extractor(steps[kept].ravel())
            heard = model.encode(pad_or_trim(feats))
            words = model.find_alignment(tok, [tokens], heard, min(feats.shape[-1], 3000))[0]

            # Deal the words back out to their lines by counting tokens.
            edges, used = np.cumsum([len(x) for x in per_line]), 0
            got = [[] for _ in members]
            for w in words:
                if used < edges[-1]:
                    row = int(np.searchsorted(edges, used, side="right"))
                    got[row].append((_real_time(kept, float(w["start"]), float(w["end"])), w["word"]))
                used += len(w["tokens"])
            for i, pieces in zip(members, got):
                found[i] = _check(_tidy(pieces), lines, i, onsets)
    tried = sum(len(members) for *_, members in groups)
    return found if sum(x is not None for x in found) >= ENOUGH * tried else [None] * len(lines)


def _check(words: list[list], lines: list[dict], i: int, onsets: np.ndarray) -> list[list] | None:
    """Tidy one line, or reject it if the text was garbled or the words fall outside its slot."""
    if "".join(w for _, w in words).split() != lines[i]["text"].split():
        return None
    listed, after = lines[i]["t"], lines[i + 1]["t"] if i + 1 < len(lines) else float("inf")
    words[0][1] = words[0][1].lstrip()
    _first_word(words, listed, onsets)
    inner = [at for at, _ in words]
    if inner != sorted(inner) or inner[-1] > after + TRUST or (len(inner) > 1 and inner[1] < listed - TRUST):
        return None
    return words
