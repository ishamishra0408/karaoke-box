"""Rules for placing words exactly. The sound model itself is checked on real songs, not here."""
import hashlib

import numpy as np
import pytest
import torch

from app import fine, words


def test_spelling_for_the_model():
    assert [fine._letters(w) for w in (" Don’t,", "Café", "'cause", "—", "雨")] == ["don't", "cafe", "cause", "", ""]


def test_words_land_where_their_letters_are_heard():
    letters = {"-": 0, "a": 1, "b": 2, "*": 3}
    heard = torch.full((200, 4), -9.0)
    heard[:, 0] = -0.1                                  # silence everywhere, except:
    for step, letter in ((60, 1), (120, 2)):            # "a" at 1.2 s and "b" at 2.4 s
        heard[step, 0], heard[step, letter] = -9.0, -0.1
    got = fine._place(heard, letters, ["a", "b"], 0.0, 4.0)
    assert np.allclose(got, [1.2, 2.4], atol=0.03)
    assert fine._place(heard, letters, ["abab"], 1.0, 1.06) is None   # no room for the letters


def test_unbelievable_times_are_not_used():
    rough = [10.0, 11.0]
    usual = [10.0 + fine.USUAL, 11.0 + fine.USUAL]
    assert fine._merge(rough, [10.2, 11.3], [0, 1]) == [10.2, 11.3]
    assert fine._merge(rough, None, []) == usual
    assert fine._merge(rough, [13.0, 14.0], [0, 1]) == usual          # the whole line jumps
    assert fine._merge(rough, [10.1, 14.0], [0, 1]) == usual          # one word jumps


def test_unspellable_words_move_with_their_neighbours():
    got = fine._merge([10.0, 11.0, 12.0], [10.2, 12.4], [0, 2])
    assert np.allclose(got, [10.2, 11.2, 12.4])


def test_lines_stay_in_order_and_untimed_lines_stay_untimed(monkeypatch):
    def broken(voice):
        raise OSError("no connection")
    monkeypatch.setattr(fine, "_hear", broken)
    rough = [[[1.0, "a"], [2.0, " b"]], None, [[1.9, "c"], [3.0, " d"]]]
    monkeypatch.setattr(words, "align", lambda voice, lines: rough)
    got, worked = fine.align(np.zeros(16000 * 5, np.float32), [{}] * 3)
    assert not worked
    assert got[1] is None and [w for line in got if line for _, w in line] == ["a", " b", "c", " d"]
    times = [t for line in got if line for t, _ in line]
    assert times == sorted(times) and times[0] == round(1.0 + fine.USUAL, 2)


def test_other_scripts_dont_need_the_model(monkeypatch):
    monkeypatch.setattr(fine, "_hear", lambda voice: pytest.fail("model loaded for nothing"))
    got, worked = fine.refine(np.zeros(16000 * 5, np.float32), [[[1.0, "ठहर"], [2.0, " जा"]], None])
    assert worked and got == [[[1.0 + fine.USUAL, "ठहर"], [2.0 + fine.USUAL, " जा"]], None]


def test_a_broken_model_file_is_downloaded_again(monkeypatch, tmp_path):
    good, sent = b"the whole model", []
    source = tmp_path / "source"
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    monkeypatch.setattr(fine, "MODEL", source.as_uri())
    monkeypatch.setattr(fine, "MODEL_SIZE", len(good))
    monkeypatch.setattr(fine, "MODEL_SHA256", hashlib.sha256(good).hexdigest())
    file = tmp_path / "checkpoints" / "mms_fa.pt"

    source.write_bytes(good[:5])                    # the connection drops
    with pytest.raises(RuntimeError):
        fine.fetch()
    assert not file.exists()

    file.write_bytes(good[:5])                      # a broken copy from an older version
    source.write_bytes(good)
    assert fine.fetch() == file and file.read_bytes() == good
    source.unlink()                                 # whole now, so nothing is fetched
    assert fine.fetch() == file
