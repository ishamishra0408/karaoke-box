"""Place each word more exactly, using a model trained to line letters up with sound.

words.py is good at finding which stretch each line is sung in, but its word times run
early: usually by a tenth of a second, and for some lines much more. This listens again
inside each line and moves its words to where their letters are heard. Words in other
scripts, such as Devanagari, can't be spelled for the model and keep words.py's times.
"""
import logging
import re
import unicodedata
from pathlib import Path

import numpy as np

from . import words

RATE = 16000
STEP = 320             # the model gives its answer for every 20 ms of sound
PIECE, EDGE = 20, 2    # seconds heard at a time, and the overlap either side
MODEL = "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt"
MODEL_SIZE, MODEL_SHA256 = 1_262_047_414, "20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680"
log = logging.getLogger("backing-track")
USUAL = 0.11           # how early words.py tends to be, for lines that can't be placed better


def _letters(word: str) -> str:
    """The word as the model spells it: a to z and apostrophes. Empty for other scripts."""
    word = unicodedata.normalize("NFKD", word.casefold().replace("’", "'"))
    return re.sub(r"[^a-z']", "", "".join(c for c in word if not unicodedata.combining(c))).strip("'")


def fetch() -> Path:
    """Download the model (about 1.2 GB) unless a whole copy is already here."""
    import torch

    file = Path(torch.hub.get_dir()) / "checkpoints" / "mms_fa.pt"
    if not file.exists() or file.stat().st_size != MODEL_SIZE:
        file.parent.mkdir(parents=True, exist_ok=True)
        # Checked before it takes its final name, so a dropped connection leaves nothing behind.
        torch.hub.download_url_to_file(MODEL, str(file), hash_prefix=MODEL_SHA256, progress=False)
    return file


def _hear(voice: np.ndarray):
    """How likely each letter is at each step of the song, and the model's letter numbers."""
    import torch
    from torchaudio.pipelines import MMS_FA

    place = "mps" if torch.backends.mps.is_available() else "cpu"
    # It isn't kept in memory between songs.
    saved = {"file_name": fetch().name, "weights_only": True}
    model = MMS_FA.get_model(with_star=True, dl_kwargs=saved).to(place).eval()
    out = []
    for at in range(0, len(voice), PIECE * RATE):
        lo, hi = max(0, at - EDGE * RATE), min(len(voice), at + (PIECE + EDGE) * RATE)
        if hi - lo < RATE // 2:
            break
        with torch.inference_mode():
            heard = model(torch.from_numpy(voice[lo:hi].astype(np.float32))[None].to(place))[0][0].cpu()
        first = (at - lo) // STEP
        out.append(heard[first : first + (min(len(voice), at + PIECE * RATE) - at) // STEP])
    del model
    if place == "mps":
        torch.mps.empty_cache()
    return torch.cat(out), MMS_FA.get_dict()


def _place(heard, letters: dict, spelled: list[str], start: float, end: float) -> list[float] | None:
    """When each word starts between `start` and `end`. Other sounds around the line are allowed for."""
    import torch
    import torchaudio.functional as F

    lo, hi = max(0, int(start * RATE / STEP)), min(len(heard), int(end * RATE / STEP))
    target, firsts = [letters["*"]], []
    for word in spelled:
        firsts.append(len(target))
        target += [letters[c] for c in word]
    target.append(letters["*"])
    repeats = sum(a == b for a, b in zip(target, target[1:]))
    if hi - lo < len(target) + repeats + 2:
        return None
    path, score = F.forced_align(heard[None, lo:hi], torch.tensor([target]), blank=0)
    spans = F.merge_tokens(path[0], score[0].exp())
    return [(lo + spans[k].start) * STEP / RATE for k in firsts]


def _merge(rough: list[float], exact: list[float] | None, known: list[int]) -> list[float]:
    """Use the exact times where they are believable, else the rough ones without their usual bias."""
    later = [t + USUAL for t in rough]
    if not exact:
        return later
    moved = np.array([e - rough[k] for e, k in zip(exact, known)])
    if not -0.3 <= np.median(moved) <= 0.8 or np.abs(moved).max() > 2.5:
        return later
    out = dict(zip(known, exact))
    # A word with no letters the model knows moves along with its neighbours.
    for k in range(len(rough)):
        if k not in out:
            out[k] = rough[k] + float(moved[np.abs(np.array(known) - k).argmin()])
    times = [out[k] for k in range(len(rough))]
    return list(np.maximum.accumulate(times))


def refine(voice: np.ndarray, found: list[list | None]) -> tuple[list[list | None], bool]:
    """`found` is what words.align worked out. Returns the same words with better times, and
    False if the model couldn't be used, so that it's worth trying again later."""
    heard, worked = None, True
    if any(_letters(w) for line in found if line for _, w in line):
        try:
            heard, letters = _hear(voice)
        except Exception as err:     # no connection for the download, or not enough memory
            log.warning("Word times left rough: %s", err)
            worked = False
    out, length = [], len(voice) / RATE
    for i, line in enumerate(found):
        if not line:
            out.append(line)
            continue
        rough = [t for t, _ in line]
        spelled = [_letters(w) for _, w in line]
        known = [k for k, w in enumerate(spelled) if w]
        exact = None
        if heard is not None and known:
            before = next((x[-1][0] for x in reversed(found[:i]) if x), 0.0)
            after = next((x[0][0] for x in found[i + 1 :] if x), length)
            start = max(rough[0] - 0.8, before + 0.1)
            end = min(after + 0.5, rough[-1] + 5, length)
            exact = _place(heard, letters, [spelled[k] for k in known], start, end)
        times = _merge(rough, exact, known)
        # Never start before the last word of the line above.
        floor = next((x[-1][0] + 0.05 for x in reversed(out) if x), 0.0)
        out.append([[round(max(t, floor), 2), w] for t, (_, w) in zip(times, line)])
    return out, worked


def align(voice: np.ndarray, lines: list[dict]) -> tuple[list[list | None], bool]:
    return refine(voice, words.align(voice, lines))
