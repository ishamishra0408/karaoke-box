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

# Krumhansl-Kessler and Temperley key profiles, averaged after normalising.
_PROFILES = {
    "major": [
        [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0],
    ],
    "minor": [
        [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
        [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0],
    ],
}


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


def detect_key(audio: np.ndarray) -> dict:
    """Best-guess key plus the runner-up. Pass audio without drums."""
    mono = librosa.resample(audio.mean(0), orig_sr=SR, target_sr=22050)
    if np.abs(mono).max() < 1e-4:
        raise AudioError("No pitched sound found, so there is no key to detect.")
    chroma = librosa.feature.chroma_cqt(y=mono, sr=22050, bins_per_octave=36, n_octaves=6)
    level = librosa.feature.rms(y=mono, hop_length=512)[0]
    n = min(chroma.shape[1], level.size)
    hist = _unit((chroma[:, :n] * level[:n]).sum(1))

    scores = []
    for mode, profiles in _PROFILES.items():
        profile = _unit(sum(_unit(p) for p in profiles))
        for tonic in range(12):
            scores.append((float(hist @ np.roll(profile, tonic)), tonic, mode))
    scores.sort(reverse=True)
    (s1, t1, m1), (s2, t2, m2) = scores[:2]
    return {
        "tonic": t1,
        "mode": m1,
        "sure": s1 - s2 > 0.08,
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
