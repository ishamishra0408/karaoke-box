"""Audio pipeline: decode -> split stems -> detect key -> shift -> encode.

Arrays are float32, shaped (channels, samples), at SR.
"""
import math
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import librosa
import numpy as np
import soundfile as sf
from pedalboard import time_stretch
from pedalboard.io import AudioFile

SR = 44100
VOICE_SR = 16000
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# How much each note is heard in a key, counted from its home note. Two patterns from
# classical music (Krumhansl-Kessler, Temperley) and one from modern music (Faraldo's
# "bgate"), because pop in a minor key mostly uses the plain 7th and classical the raised one.
_PROFILES = {
    "major": [
        [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0],
        [1.0, 0.0, 0.42, 0.0, 0.53, 0.37, 0.0, 0.77, 0.0, 0.38, 0.21, 0.30],
    ],
    "minor": [
        [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
        [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0],
        [1.0, 0.0, 0.36, 0.39, 0.0, 0.38, 0.0, 0.74, 0.27, 0.0, 0.42, 0.23],
    ],
}
# How much each chord belongs to a key: major chords on each note, then minor chords.
_CHORDS = {
    "major": [[1, 0, 0, 0, 0, 0.7, 0, 0.7, 0, 0, 0.2, 0], [0, 0, 0.4, 0, 0.3, 0, 0, 0, 0, 0.5, 0, 0]],
    "minor": [[0, 0, 0, 0.5, 0, 0, 0, 0.3, 0.5, 0, 0.6, 0], [1, 0, 0, 0, 0, 0.6, 0, 0.4, 0, 0, 0, 0]],
}
_CHORD_WEIGHT = 1.5   # chords against single notes
_SURE = 0.12          # lead over the runner-up. On 309 unseen chart songs, 90% of keys this clear were right


# Rubber Band's finer engine rounds its internal speed, so most exact-semitone
# shifts run up to 0.18% fast or slow and slide away from the unshifted drums.
# These nudges (in cents, too small to hear) land on a step with no error.
# Measured for the pinned pedalboard version; the timing test covers all of them.
_NUDGE = {-6: -1.54, -5: -0.06, -4: -1.84, -3: -3.06, -2: 0.94, -1: -2.07, 0: 0.0,
          1: -2.25, 2: 1.37, 3: 3.46, 4: 3.37, 5: 0.30, 6: 3.00}


class AudioError(Exception):
    """Message is safe to show to the user."""


def _run_ffmpeg(*args):
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *map(str, args)],
        capture_output=True,
        text=True,
    )
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-400:]}")


def decode(src: Path, dst: Path) -> np.ndarray:
    _run_ffmpeg("-i", src, "-vn", "-ac", 2, "-ar", SR, "-c:a", "pcm_f32le", dst)
    return load(dst)


def load(path: Path) -> np.ndarray:
    return sf.read(path, dtype="float32", always_2d=True)[0].T


_model = None
_model_lock = threading.Lock()


def separate(mix: np.ndarray, on_progress=lambda p: None) -> dict[str, np.ndarray]:
    """Split a stereo mix into drums / bass / other / vocals."""
    global _model
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    with _model_lock:
        if _model is None:
            _model = get_model("htdemucs").eval()
        wav = torch.from_numpy(mix)
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        x = ((wav - mean) / std)[None]
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        net, overlap = _model.models[0], 0.25
        total = math.ceil(x.shape[-1] / ((1 - overlap) * float(net.segment) * SR))
        done = 0

        def count(*_):
            nonlocal done
            done += 1
            on_progress(min(done / total, 1.0))

        hook = net.register_forward_hook(count)
        try:
            with torch.no_grad():
                out = apply_model(_model, x, device=device, shifts=1, split=True, overlap=overlap)[0]
        finally:
            hook.remove()
        out = (out * std + mean).cpu().numpy().astype(np.float32)
        if device == "mps":
            torch.mps.empty_cache()
    return dict(zip(_model.sources, out))


def _unit(v):
    v = np.asarray(v, dtype=float)
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-12)


def _chords_heard(chroma: np.ndarray, block: int = 22) -> np.ndarray:
    """How long each chord lasts, as 12 major then 12 minor. Every half second counts as
    the chord that fits it best, with its neighbours smoothing out passing notes."""
    n = chroma.shape[1] // block
    if n < 3:
        return np.zeros((2, 12))
    x = chroma[:, : n * block].reshape(12, n, block).mean(2)
    loud = x.max(0)
    x = x - x.mean(0)
    x = x / (np.linalg.norm(x, axis=0) + 1e-9)
    shapes = np.array([np.roll(_unit(np.isin(np.arange(12), notes)), root)
                       for notes in ((0, 4, 7), (0, 3, 7)) for root in range(12)])
    fit = np.array([np.convolve(row, np.ones(3) / 3, "same") for row in shapes @ x])
    return np.bincount(fit.argmax(0)[loud > 0.05 * loud.mean()], minlength=24).reshape(2, 12).astype(float)


def detect_key(audio: np.ndarray) -> dict:
    """Best-guess key plus the runner-up. Pass audio without drums."""
    mono = librosa.resample(audio.mean(0), orig_sr=SR, target_sr=22050)
    if np.abs(mono).max() < 1e-4:
        raise AudioError("No pitched sound found, so there is no key to detect.")
    chroma = librosa.feature.chroma_cqt(y=mono, sr=22050, bins_per_octave=36, n_octaves=6)
    level = librosa.feature.rms(y=mono, hop_length=512)[0]
    n = min(chroma.shape[1], level.size)
    chroma = chroma[:, :n] * level[:n]
    heard = _chords_heard(chroma)
    notes, chords = _unit(chroma.sum(1)), _unit(np.sqrt(heard))

    scores = []
    for mode in _PROFILES:
        old1, old2, new = (_unit(p) for p in _PROFILES[mode])
        profile, theory = _unit(_unit(old1 + old2) + new), _unit(_CHORDS[mode])
        for tonic in range(12):
            score = notes @ np.roll(profile, tonic) + _CHORD_WEIGHT * (chords * np.roll(theory, tonic, axis=1)).sum()
            scores.append((float(score) / (1 + _CHORD_WEIGHT), tonic, mode))
    scores.sort(reverse=True)
    (s1, t1, m1), (s2, t2, m2) = scores[:2]
    return {
        "tonic": t1,
        "mode": m1,
        "sure": bool(s1 - s2 > _SURE and np.count_nonzero(heard) > 2),   # one or two chords fit several keys
        "alt": {"tonic": t2, "mode": m2},
    }


def _shift_piece(audio: np.ndarray, semitones: int) -> np.ndarray:
    out = time_stretch(
        audio, SR, stretch_factor=1.0, pitch_shift_in_semitones=semitones + _NUDGE[semitones] / 100,
        high_quality=True, preserve_formants=False,
    )
    n = audio.shape[1]
    return out[:, :n] if out.shape[1] >= n else np.pad(out, ((0, 0), (0, n - out.shape[1])))


def _quiet_point(audio: np.ndarray, near: int, reach: int = 2 * SR, frame: int = SR // 16) -> int:
    """Quietest spot around `near`, so a join there can't be heard."""
    lo = max(0, near - reach)
    power = (audio[:, lo : near + reach] ** 2).mean(0)
    count = power.size // frame
    level = power[: count * frame].reshape(count, frame).mean(1)
    return lo + int(level.argmin()) * frame + frame // 2


def shift(audio: np.ndarray, semitones: int, pieces: int = 8) -> np.ndarray:
    """Change pitch by -6 to +6 semitones, keep tempo and length.

    Long audio is cut into pieces shifted in parallel, then crossfaded back
    together at quiet moments. It is about four times faster.
    """
    if semitones == 0:
        return audio
    n = audio.shape[1]
    pieces = min(pieces, n // (10 * SR))
    if pieces < 2:
        return _shift_piece(audio, semitones)

    cuts = [0, *(_quiet_point(audio, i * n // pieces) for i in range(1, pieces)), n]
    context, half = SR, SR // 66  # 1 s of run-in either side; 30 ms crossfade

    def work(i):
        a, b = cuts[i], cuts[i + 1]
        lo, hi = max(0, a - context), min(n, b + context)
        start, stop = max(0, a - half), min(n, b + half)
        return start, _shift_piece(audio[:, lo:hi], semitones)[:, start - lo : stop - lo]

    with ThreadPoolExecutor(pieces) as pool:
        parts = list(pool.map(work, range(pieces)))
    out = np.zeros_like(audio)
    ramp = np.linspace(0, 1, 2 * half, dtype=np.float32)
    for i, (start, part) in enumerate(parts):
        part = part.copy()
        if i:
            part[:, : 2 * half] *= ramp
        if i < pieces - 1:
            part[:, -2 * half :] *= ramp[::-1]
        out[:, start : start + part.shape[1]] += part
    return out


def save_stems(stems: dict, folder: Path):
    """Keep what rendering needs (drums, and everything pitched except vocals), plus
    a small copy of the vocals for timing the words."""
    voice = librosa.resample(stems["vocals"].mean(0), orig_sr=SR, target_sr=VOICE_SR)
    sf.write(folder / "voice.flac", np.clip(voice, -1, 1), VOICE_SR, subtype="PCM_16")
    tonal, drums = stems["bass"] + stems["other"], stems["drums"]
    peak = max(np.abs(a).max() for a in (tonal, drums, tonal + drums))
    gain = min(1.0, 0.97 / max(peak, 1e-9))
    for name, a in (("tonal", tonal), ("drums", drums)):
        sf.write(folder / f"{name}.flac", (a * gain).T, SR, subtype="PCM_24")


def load_pitched(folder: Path) -> np.ndarray:
    """Everything but the drums, from a saved song."""
    tonal = load(folder / "tonal.flac")
    if (folder / "voice.flac").exists():
        voice, _ = sf.read(folder / "voice.flac", dtype="float32")
        voice = librosa.resample(voice, orig_sr=VOICE_SR, target_sr=SR)[: tonal.shape[1]]
        tonal[:, : voice.size] += voice
    return tonal


def render(folder: Path, semitones: int, dst: Path):
    """Shift the pitched parts only; drums have no key and smear when shifted."""
    mix = shift(load(folder / "tonal.flac"), semitones) + load(folder / "drums.flac")
    mix *= min(1.0, 0.97 / max(np.abs(mix).max(), 1e-9))
    part = dst.with_name("part_" + dst.name)
    sf.write(part, mix.T, SR, subtype="PCM_16")
    part.replace(dst)


def encode_m4a(flac: Path, dst: Path):
    """A copy for playing in the browser. Safari loses its place in FLAC files: after a jump it
    can play a spot many seconds from the one it reports, which puts the lyrics out of sync."""
    part = dst.with_name("part_" + dst.name)
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "256000", str(flac), str(part)],
                   check=True, capture_output=True, timeout=120)
    part.replace(dst)


def encode_mp3(flac: Path, dst: Path):
    part = dst.with_name("part_" + dst.name)
    with AudioFile(str(part), "w", SR, 2, quality=320) as out:
        out.write(load(flac))
    part.replace(dst)
