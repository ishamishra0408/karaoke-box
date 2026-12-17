"""Server behaviour with downloading and audio work replaced by quick stand-ins."""
import json
import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import audio, fine, lyrics, server, sources

A, B = "aaaaaaaaaaa", "bbbbbbbbbbb"


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA", tmp_path / "data")
    monkeypatch.setattr(server, "worker", server.ThreadPoolExecutor(max_workers=1))
    for d in (server.jobs, server.stops, server.tabs, server.wanted):
        d.clear()
    calls = {"separate": 0, "rendered": [], "gate": threading.Event()}
    calls["gate"].set()

    def download(vid, folder, on_progress):
        (folder / "source.webm").write_bytes(b"x")
        on_progress(1.0)
        return {"id": vid, "title": 'A/B: "song"', "channel": "", "duration": 3}, folder / "source.webm"

    def separate(mix, on_progress):
        calls["separate"] += 1
        for i in range(100):
            on_progress(i / 100)
            if calls["gate"].wait(0.02):
                break
        t = np.arange(audio.SR * 2) / audio.SR
        s = np.stack([0.2 * np.sin(2 * np.pi * 261.63 * t)] * 2).astype(np.float32)
        return {"drums": s * 0, "bass": s, "other": s, "vocals": s * 0}

    real = audio.render

    def render(folder, semis, dst):
        calls["rendered"].append(semis)
        time.sleep(0.3)
        real(folder, 0, dst)

    monkeypatch.setattr(sources, "download", download)
    monkeypatch.setattr(audio, "decode", lambda src, dst: np.zeros((2, 10), np.float32))
    monkeypatch.setattr(audio, "separate", separate)
    monkeypatch.setattr(audio, "render", render)
    with TestClient(server.app, base_url="http://localhost") as c:
        c.calls = calls
        yield c


def finish(web, vid, want="ready"):
    for _ in range(300):
        job = web.get(f"/api/songs/{vid}").json()
        if job.get("stage") in ("ready", "failed"):
            assert job["stage"] == want, job
            return job
        time.sleep(0.02)
    raise AssertionError(job)


def load(web, vid):
    web.post("/api/songs", json={"video_id": vid})
    return finish(web, vid)


def test_song_to_download(web):
    load(web, A)
    assert web.get(f"/api/songs/{A}/audio?shift=2").status_code == 404  # GET never renders
    assert web.post(f"/api/songs/{A}/versions", json={"shift": 2}).status_code == 200
    assert web.get(f"/api/songs/{A}/audio?shift=2").headers["content-type"] == "audio/mp4"
    r = web.get(f"/api/songs/{A}/audio?shift=2&download=true&key=D%20major")
    assert r.status_code == 200 and "D%20major" in r.headers["content-disposition"]


def test_deleted_files_are_processed_again(web):
    load(web, A)
    server.shutil.rmtree(server.DATA)
    r = web.post(f"/api/songs/{A}/versions", json={"shift": 1})
    assert r.status_code == 404 and "Paste the link again" in r.json()["detail"]
    load(web, A)
    assert web.calls["separate"] == 2
    assert web.post(f"/api/songs/{A}/versions", json={"shift": 1}).status_code == 200


def test_abandoned_key_changes_are_skipped(web):
    load(web, A)
    codes = {}

    def ask(s):
        codes[s] = web.post(f"/api/songs/{A}/versions", json={"shift": s}).status_code

    threads = []
    for s in (1, 2, 3, 4):
        threads.append(threading.Thread(target=ask, args=(s,)))
        threads[-1].start()
        time.sleep(0.04)
    [t.join() for t in threads]
    assert web.calls["rendered"] == [1, 4]
    assert codes == {1: 200, 2: 409, 3: 409, 4: 200}


def test_cancel_frees_the_queue_and_can_restart(web):
    web.calls["gate"].clear()
    web.post("/api/songs", json={"video_id": A})
    time.sleep(0.1)
    assert web.post("/api/songs", json={"video_id": B}).json() == {"stage": "waiting", "behind": True}
    web.delete(f"/api/songs/{A}")
    assert web.get(f"/api/songs/{A}").status_code == 404
    web.post("/api/songs", json={"video_id": A})
    web.calls["gate"].set()
    finish(web, B)
    finish(web, A)


def test_cancel_keeps_finished_songs(web):
    load(web, A)
    web.delete(f"/api/songs/{A}")
    assert web.get(f"/api/songs/{A}").json()["stage"] == "ready"


def test_failure_hides_internals_then_retry_works(web, monkeypatch):
    good = audio.separate

    def bad(*_):
        raise ValueError("operands could not be broadcast")

    monkeypatch.setattr(audio, "separate", bad)
    web.post("/api/songs", json={"video_id": A})
    assert "broadcast" not in finish(web, A, "failed")["error"]
    monkeypatch.setattr(audio, "separate", good)
    load(web, A)


def test_song_in_use_is_not_evicted(web, monkeypatch):
    monkeypatch.setattr(server, "KEEP_SONGS", 2)
    load(web, A)
    web.post(f"/api/songs/{A}/versions", json={"shift": 0})
    for i in range(3):
        load(web, f"cccccccccc{i}")
        assert web.get(f"/api/songs/{A}/audio?shift=0").status_code == 200
    assert len(list(server.DATA.iterdir())) == 2


def test_startup_clears_half_done_songs(web):
    load(web, A)
    (server.DATA / B).mkdir()
    (server.DATA / "notes").mkdir()
    server._clear_unfinished()
    assert sorted(p.name for p in server.DATA.iterdir()) == [A, "notes"]


@pytest.mark.parametrize("shift", [-7, 7, 99])
def test_out_of_range_shift_is_refused(web, shift):
    assert web.post(f"/api/songs/{A}/versions", json={"shift": shift}).status_code == 422


def test_other_sites_cannot_drive_it(web):
    assert web.get("/", headers={"Host": "evil.com"}).status_code == 400
    r = web.post(f"/api/songs/{A}/versions", content='{"shift": 1}', headers={"Content-Type": "text/plain"})
    assert r.status_code == 422


def test_spotify_share_links(monkeypatch):
    track = "11dFghVXANMlKmJXsNCbNl"
    pages = {"https://spotify.link/AbCd1234": f"https://open.spotify.com/track/{track}?si=1",
             "https://spotify.link/Album123": "https://open.spotify.com/album/x",
             "https://spotify.link/Evil1234": "http://127.0.0.1:8765/"}
    asked = []

    def get(url, **_):
        asked.append(url)
        return sources.httpx.Response(307, headers={"location": pages[url]}, request=sources.httpx.Request("GET", url))

    monkeypatch.setattr(sources.httpx, "get", get)
    assert sources.parse_link("https://spotify.link/AbCd1234") == ("spotify", track)
    for bad in ("Album123", "Evil1234"):
        with pytest.raises(sources.SourceError, match="share link"):
            sources.parse_link(f"https://spotify.link/{bad}")
    assert all(u.startswith("https://spotify.link/") for u in asked)


def test_words_are_timed_once_and_never_overwrite_newer_lyrics(web, monkeypatch):
    load(web, A)
    assert web.post(f"/api/songs/{A}/words", json={}).status_code == 404  # no lyrics yet
    sets = {"": "one two", "other": "three four"}
    monkeypatch.setattr(lyrics, "find", lambda v, t, a, search: {"track": "x", "artist": "y", "unsure": False,
                                                                "lines": [{"t": 0.5, "text": sets[search]}]})
    runs = []

    def align(voice, lines):
        runs.append(lines[0]["text"])
        if len(runs) == 1:  # the user switches lyrics while the first ones are being timed
            web.post(f"/api/songs/{A}/lyrics", json={"search": "other"})
        return [[[0.5, w] for w in lines[0]["text"].split()]], True

    monkeypatch.setattr(fine, "align", align)
    web.post(f"/api/songs/{A}/lyrics", json={})
    assert web.post(f"/api/songs/{A}/words", json={}).json()["lines"][0]["text"] == "one two"
    now = web.post(f"/api/songs/{A}/lyrics", json={}).json()
    assert now["lines"][0]["text"] == "three four" and "timed" not in now
    for _ in range(2):
        got = web.post(f"/api/songs/{A}/words", json={}).json()
        assert got["timed"] and got["lines"][0]["words"] == [[0.5, "three"], [0.5, "four"]]
    assert runs == ["one two", "three four"]


def test_words_timed_by_an_older_version_are_timed_again(web, monkeypatch):
    load(web, A)
    old = {"id": 1, "timed": True, "lines": [{"t": 0.5, "text": "one", "words": [[0.2, "one"]]}]}
    (server.DATA / A / "lyrics.json").write_text(json.dumps(old))
    monkeypatch.setattr(fine, "align", lambda voice, lines: ([[[0.5, "one"]]], True))
    shown = web.post(f"/api/songs/{A}/lyrics", json={}).json()
    assert "timed" not in shown and shown["lines"][0]["words"] == [[0.2, "one"]]
    assert web.post(f"/api/songs/{A}/words", json={}).json()["lines"][0]["words"] == [[0.5, "one"]]
    assert web.post(f"/api/songs/{A}/lyrics", json={}).json()["timed"] == server.TIMED


def test_rough_times_are_shown_but_tried_again(web, monkeypatch):
    load(web, A)
    monkeypatch.setattr(lyrics, "find", lambda *_: {"id": 1, "lines": [{"t": 0.5, "text": "one"}]})
    replies = [([[[0.4, "one"]]], False), ([[[0.5, "one"]]], True)]
    monkeypatch.setattr(fine, "align", lambda voice, lines: replies.pop(0))
    web.post(f"/api/songs/{A}/lyrics", json={})
    first = web.post(f"/api/songs/{A}/words", json={}).json()
    assert "timed" not in first and first["lines"][0]["words"] == [[0.4, "one"]]
    assert "timed" not in web.post(f"/api/songs/{A}/lyrics", json={}).json()
    second = web.post(f"/api/songs/{A}/words", json={}).json()
    assert second["timed"] == server.TIMED and second["lines"][0]["words"] == [[0.5, "one"]]


def test_songs_saved_without_vocals_are_processed_again(web):
    load(web, A)
    (server.DATA / A / "voice.flac").unlink()
    load(web, A)
    assert web.calls["separate"] == 2


def test_second_copy_leaves_unfinished_songs_alone(web):
    (server.DATA / B).mkdir(parents=True)
    with TestClient(server.app, base_url="http://localhost"):  # starts while `web` is running
        assert (server.DATA / B).exists()


def test_cancel_in_one_tab_keeps_the_song_for_another(web):
    web.calls["gate"].clear()
    for tab in ("one", "two"):
        web.post("/api/songs", json={"video_id": A, "tab": tab})
    web.delete(f"/api/songs/{A}?tab=one")
    assert web.get(f"/api/songs/{A}").status_code == 200
    web.delete(f"/api/songs/{A}?tab=two")
    assert web.get(f"/api/songs/{A}").status_code == 404
    web.calls["gate"].set()


def test_switching_to_same_words_with_other_times_is_kept(web, monkeypatch):
    load(web, A)
    times = {"": 0.5, "better": 1.5}
    monkeypatch.setattr(lyrics, "find", lambda v, t, a, search: {"id": 1, "lines": [{"t": times[search], "text": "one"}]})

    def align(voice, lines):
        web.post(f"/api/songs/{A}/lyrics", json={"search": "better"})
        return [[[lines[0]["t"], "one"]]], True

    monkeypatch.setattr(fine, "align", align)
    web.post(f"/api/songs/{A}/lyrics", json={})
    web.post(f"/api/songs/{A}/words", json={})
    assert web.post(f"/api/songs/{A}/lyrics", json={}).json()["lines"][0]["t"] == 1.5


def test_two_tabs_time_the_words_once(web, monkeypatch):
    load(web, A)
    runs = []
    monkeypatch.setattr(lyrics, "find", lambda *_: {"id": 1, "lines": [{"t": 0.5, "text": "one"}]})
    monkeypatch.setattr(fine, "align", lambda voice, lines: (runs.append(1), time.sleep(0.3), ([[[0.5, "one"]]], True))[2])
    web.post(f"/api/songs/{A}/lyrics", json={})
    threads = [threading.Thread(target=web.post, args=(f"/api/songs/{A}/words",), kwargs={"json": {}}) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(runs) == 1


def test_only_this_computer_and_the_private_network_are_answered(web):
    for host, want in (("localhost", 200), ("my-mac.tail1.ts.net", 200), ("evil.example", 400), ("ts.net.evil.example", 400)):
        assert web.get("/", headers={"host": host}).status_code == want, host


def test_saved_songs_get_their_key_checked_again_once(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DATA", tmp_path)
    monkeypatch.setattr(server, "closing", threading.Event())
    better, asked = {"tonic": 2, "mode": "minor"}, []
    monkeypatch.setattr(audio, "load_pitched", lambda folder: folder.name)
    monkeypatch.setattr(audio, "detect_key", lambda song: asked.append(song) or (better if song == A else 1 / 0))
    for vid in (A, B):
        (tmp_path / vid).mkdir()
        (tmp_path / vid / "meta.json").write_text(json.dumps({"video": {"id": vid}, "key": {"tonic": 0, "mode": "major"}}))
        os.utime(tmp_path / vid / "meta.json", (1000, 1000))
    server._recheck_keys()
    saved = {vid: json.loads((tmp_path / vid / "meta.json").read_text()) for vid in (A, B)}
    assert saved[A]["key"] == better and saved[A]["video"] == {"id": A}
    assert saved[B]["key"] == {"tonic": 0, "mode": "major"}          # one that can't be read stays as it was
    assert (tmp_path / A / "meta.json").stat().st_mtime == 1000       # opening order is kept
    asked.clear()
    server._recheck_keys()
    assert asked == [B]
    server.closing.set()                                              # shutting down doesn't wait for this
    server._recheck_keys()
    assert asked == [B]
