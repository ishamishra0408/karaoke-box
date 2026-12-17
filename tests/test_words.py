"""Word timing rules. The speech model itself is checked on real songs, not here."""
import numpy as np

from app import words


def test_groups_stay_short_and_split_at_pauses():
    lines = [{"t": float(t), "text": "x"} for t in range(0, 60, 5)] + [{"t": 60.0, "text": ""}, {"t": 90.0, "text": "y"}]
    groups = words._groups(lines, 100.0)
    assert all(end - start <= words.SPAN for start, end, _ in groups)
    assert sorted(i for *_, g in groups for i in g) == [i for i, x in enumerate(lines) if x["text"]]
    assert groups[-1][2] == [13]


def test_punctuation_joins_its_word():
    got = words._tidy([(1.0, " ("), (1.1, "oh"), (1.3, ")"), (2.0, " no"), (2.2, ","), (3.0, " \"" ), (3.1, "yes"), (3.4, "!\"")])
    assert got == [[1.0, " (oh)"], [2.0, " no,"], [3.0, ' "yes!"']]


def test_times_skip_removed_pauses():
    kept = np.r_[0:100, 500:600]                          # 4 s of silence cut out after 1 s
    assert words._real_time(kept, 0.5, 0.8) == 0.5
    assert words._real_time(kept, 0.95, 1.4) == 5.0       # mostly after the pause
    assert words._real_time(kept, 0.2, 1.05) == 0.2       # mostly before it
    assert words._real_time(kept, 1.5, 1.8) == 5.5


def test_early_first_word_moves_to_the_voice():
    line = [[8.0, "a"], [10.6, " b"]]
    words._first_word(line, 10.0, np.array([7.9, 10.2, 12.0]))
    assert line == [[10.2, "a"], [10.6, " b"]]
    fine = [[9.8, "a"], [10.6, " b"]]
    words._first_word(fine, 10.0, np.array([10.2]))
    assert fine[0][0] == 9.8


def test_bad_matches_are_rejected():
    lines = [{"t": 10.0, "text": "a b"}, {"t": 12.0, "text": "c"}]
    none = np.array([])
    assert words._check([[10.0, " a"], [10.5, " b"]], lines, 0, none) == [[10.0, "a"], [10.5, " b"]]
    assert words._check([[10.0, " a"]], lines, 0, none) is None               # a word is missing
    assert words._check([[10.0, " a"], [20.0, " b"]], lines, 0, none) is None  # far past its slot
    assert words._check([[10.0, " a"], [5.0, " b"]], lines, 0, none) is None


def test_silence_gives_whole_lines():
    assert words.align(np.zeros(16000 * 20, np.float32), [{"t": 1.0, "text": "a"}]) == [None]
