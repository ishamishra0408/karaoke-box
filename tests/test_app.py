"""Run with: .venv/bin/python -m pytest -q"""
import subprocess
import numpy as np
import soundfile as sf
import pytest

from app import audio, sources
from app.audio import SR

A4 = 440.0
ALL_SHIFTS = [s for s in range(-6, 7) if s]


def tone(midi, seconds, amp=0.1):
    t = np.arange(int(SR * seconds)) / SR
    f = A4 * 2 ** ((midi - 69) / 12)
    env = np.minimum(1, t / 0.01) * np.exp(-1.2 * t)
    return amp * env * sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 6))


def song(tonic, mode, beat=0.5):
    """Bass, triads and a small melody over a common progression."""
    if mode == "major":  # I vi IV V I IV V I
        chords = [(0, 4, 7), (9, 12, 16), (5, 9, 12), (7, 11, 14)] * 2 + [(0, 4, 7)]
        tune = [4, 2, 0, 4, 5, 4, 2, 7]
    else:  # i VI iv V i
        chords = [(0, 3, 7), (8, 12, 15), (5, 8, 12), (7, 11, 14)] * 2 + [(0, 3, 7)]
        tune = [3, 2, 0, 3, 5, 3, 2, 7]
    out = []
    for i, ch in enumerate(chords):
        bar = sum(tone(60 + tonic + n, 4 * beat) for n in ch) + tone(36 + tonic + ch[0] % 12, 4 * beat, 0.25)
        lead = np.concatenate([tone(72 + tonic + tune[(i * 2 + j) % 8], beat, 0.08) for j in range(4)])
        out.append(bar[: lead.size] + lead)
    mono = np.concatenate(out).astype(np.float32)
    return np.stack([mono, mono])


@pytest.mark.parametrize("mode", ["major", "minor"])
@pytest.mark.parametrize("tonic", range(12))
def test_detects_every_key(tonic, mode):
    key = audio.detect_key(song(tonic, mode))
    assert (key["tonic"], key["mode"]) == (tonic, mode)


MINOR, MAJOR = (0, 3, 7), (0, 4, 7)


@pytest.mark.parametrize("tonic", range(12))
@pytest.mark.parametrize("mode, chords", [
    ("minor", [(0, MINOR), (10, MAJOR), (8, MAJOR), (10, MAJOR), (0, MINOR), (10, MAJOR), (8, MAJOR), (0, MINOR)]),  # i VII VI VII
    ("major", [(0, MAJOR), (9, MINOR), (2, MINOR), (7, MAJOR)] * 2),                                                  # I vi ii V
])
def test_detects_pop_keys(tonic, mode, chords):
    """Pop in a minor key uses the plain 7th, not the raised one. Notes alone got both of these wrong."""
    mono = np.concatenate([sum(tone(57 + tonic + root + n, 2) for n in shape) + tone(33 + tonic + root, 2, 0.25)
                           for root, shape in chords]).astype(np.float32)
    key = audio.detect_key(np.stack([mono, mono]))
    assert (key["tonic"], key["mode"]) == ((9 + tonic) % 12, mode)


def test_one_held_note_is_never_sure():
    note = tone(57, 10).astype(np.float32)
    assert not audio.detect_key(np.stack([note, note]))["sure"]


def test_a_few_notes_still_get_a_key():
    mono = sum(tone(60 + n, 1) for n in (0, 4, 7)).astype(np.float32)
    key = audio.detect_key(np.stack([mono, mono]))
    assert (key["tonic"], key["mode"]) == (0, "major")


@pytest.mark.parametrize("semis", [-6, -3, -1, 1, 2, 5])
def test_shift_moves_key_and_keeps_length(semis):
    src = song(0, "major")
    out = audio.shift(src, semis)
    assert out.shape == src.shape
    key = audio.detect_key(out)
    assert (key["tonic"], key["mode"]) == (semis % 12, "major")


@pytest.mark.parametrize("semis", ALL_SHIFTS)
def test_shift_is_accurate_to_a_few_cents(semis):
    t = np.arange(SR * 4) / SR
    sine = np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32)
    out = audio.shift(sine, semis)[0][SR : SR * 3]
    spec = np.abs(np.fft.rfft(out * np.hanning(out.size), 2**20))
    got = spec.argmax() * SR / 2**20
    assert abs(1200 * np.log2(got / (440 * 2 ** (semis / 12)))) < 4


@pytest.mark.parametrize("pieces", [1, 8])
@pytest.mark.parametrize("semis", ALL_SHIFTS)
def test_shifted_parts_stay_in_time_with_drums(semis, pieces):
    """Over 90 s, plucks every half second must still land on the beat, at the end too."""
    src = np.zeros((1, SR * 90), np.float32)
    starts = [int(SR * (1 + 0.5 * i)) for i in range(176)]
    for s in starts:
        p = tone(60, 0.35, 0.4)
        src[:, s : s + p.size] += p
    out = audio.shift(src, semis, pieces)
    assert out.shape == src.shape

    def attacks(x):  # loudness rises, in 0.5 ms steps
        return np.maximum(np.diff(np.convolve(np.abs(x), np.ones(220) / 220, "same")[::22], prepend=0), 0)

    a, b = attacks(src[0]), attacks(out[0])
    lag = []
    for s in starts:
        k = s // 22
        match = [a[k - 40 : k + 60] @ b[k - 40 + d : k + 60 + d] for d in range(-200, 201)]
        lag.append((np.argmax(match) - 200) * 22 / SR * 1000)
    first, last = np.median(lag[:20]), np.median(lag[-20:])
    assert abs(last - first) < 3, "drifts"
    assert np.percentile(np.abs(lag), 95) < 20


V, T = "dQw4w9WgXcQ", "11dFghVXANMlKmJXsNCbNl"


@pytest.mark.parametrize("link,want", [
    (f"https://www.youtube.com/watch?v={V}", ("youtube", V)),
    (f"https://www.youtube.com/watch?app=desktop&v={V}&list=PL1&t=3s", ("youtube", V)),
    (f"https://youtu.be/{V}?si=abc", ("youtube", V)),
    (f"music.youtube.com/watch?v={V}", ("youtube", V)),
    (f"https://m.youtube.com/shorts/{V}", ("youtube", V)),
    (f"https://open.spotify.com/track/{T}?si=1", ("spotify", T)),
    (f"https://open.spotify.com/intl-de/track/{T}", ("spotify", T)),
    (f"  spotify:track:{T} ", ("spotify", T)),
])
def test_good_links(link, want):
    assert sources.parse_link(link) == want


@pytest.mark.parametrize("link", [
    "", "hello", "https://soundcloud.com/a/b", "http://localhost:8765/", "file:///etc/passwd",
    f"https://youtube.com.evil.com/watch?v={V}", f"https://evil.com/?u=youtube.com/watch?v={V}",
    "https://www.youtube.com/playlist?list=PL123", "https://www.youtube.com/watch?v=--exec",
    "https://open.spotify.com/album/11dFghVXANMlKmJXsNCbNl", "http://[bad",
])
def test_bad_links(link):
    with pytest.raises(sources.SourceError):
        sources.parse_link(link)


def test_joins_between_pieces_are_inaudible():
    """Parallel pieces must match a single-pass shift in level, with no clicks."""
    src = np.concatenate([song(2, "major"), song(9, "minor"), song(2, "major")], axis=1)
    whole, split = audio.shift(src, 2, pieces=1), audio.shift(src, 2, pieces=5)
    assert split.shape == src.shape
    f = SR // 20

    def level(x):
        m = x[0][: x.shape[1] // f * f].reshape(-1, f)
        return 10 * np.log10((m**2).mean(1) + 1e-6)

    assert np.abs(level(whole) - level(split)).max() < 3
    assert np.abs(np.diff(split[0])).max() < 1.5 * np.abs(np.diff(whole[0])).max()


def test_playback_copy_keeps_time(tmp_path):
    """Browsers play the M4A, so it must start and end exactly where the FLAC does."""
    n = audio.SR * 5
    clicks = np.zeros((n, 2), np.float32)
    marks = [int(audio.SR * t) for t in (0.5, 2.0, 4.5)]
    for m in marks:
        clicks[m : m + 200] = 0.8
    sf.write(tmp_path / "a.flac", clicks, audio.SR)
    audio.encode_m4a(tmp_path / "a.flac", tmp_path / "a.m4a")
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16", tmp_path / "a.m4a", tmp_path / "back.wav"], check=True)
    back, sr = sf.read(tmp_path / "back.wav")
    assert sr == audio.SR and abs(len(back) - n) < 0.01 * sr
    for m in marks:
        near = np.abs(back[m - 2000 : m + 2000, 0])
        assert abs(int(np.argmax(near > 0.4)) - 2000) < 0.005 * sr
    assert not list(tmp_path.glob("part_*"))
