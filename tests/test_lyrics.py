"""All lyric text here is made up for the tests."""
import pytest

from app import lyrics
from app.sources import SourceError

LRC = "[ar:Someone]\n[00:10.50]first made up line\n[00:05]<00:05.1>opening <00:05.9>words\n[00:20.00][01:20.00]repeated bit\n[00:30.00]\nno stamp"


def hit(name="Blue Kettle", artist="The Testers", duration=200, synced=LRC):
    return {"id": 1, "trackName": name, "artistName": artist, "duration": duration, "syncedLyrics": synced}


def pick(results, seconds=200, about="The Testers - Blue Kettle", title="The Testers - Blue Kettle", **k):
    return lyrics.pick(results, seconds, about, title, **k)


def video(title, channel="z", duration=200):
    return {"title": title, "channel": channel, "duration": duration}


def test_parse():
    assert lyrics.parse(LRC) == [
        {"t": 5.0, "text": "opening words"}, {"t": 10.5, "text": "first made up line"},
        {"t": 20.0, "text": "repeated bit"}, {"t": 30.0, "text": ""}, {"t": 80.0, "text": "repeated bit"}]
    assert lyrics.parse("") == []


def test_parse_offset_and_translations():
    assert lyrics.parse("[offset:+500]\n[00:10.00]a b")[0]["t"] == 9.5
    assert lyrics.parse("[offset:-500]\n[00:10.00]a b")[0]["t"] == 10.5
    assert lyrics.parse("[00:10.00]uno dos\n[00:10.00]one two") == [{"t": 10.0, "text": "uno dos\none two"}]


@pytest.mark.parametrize("title,channel,want", [
    ("The Testers - Blue Kettle (Official Music Video) [HD]", "TestersVEVO", "The Testers Blue Kettle"),
    ("Blue Kettle", "The Testers - Topic", "The Testers Blue Kettle"),
    ("Neela Ketli Full Song | Some Film | Star One, Star Two | Singer", "Big Label", "Neela Ketli"),
    ("The Testers - Blue Kettle ft. Somebody", "x", "The Testers Blue Kettle"),
    ("Neela Ketli Full Video - FILM | Star One", "Big Label", "Neela Ketli"),
    ("TESTERS (테스터즈) 'Kettle' Official MV", "BIG LABELS", "TESTERS Kettle"),
])
def test_queries_include_a_short_one(title, channel, want):
    assert want in lyrics.queries(video(title, channel))


def test_prefers_right_length_and_sung_version():
    got = pick([hit(duration=230), hit(name="Blue Kettle (Instrumental)"), hit(artist="The Testers Karaoke"), hit(duration=201)])
    assert got["track"] == "Blue Kettle" and got["gap"] == 1


@pytest.mark.parametrize("wrong", [
    hit(name="Red Teapot"), hit(artist="Nobody Else"), hit(artist="The Others"), hit(name="Blue", artist="The Others"),
    hit(synced=None), hit(synced="plain words only"),
])
def test_rejects_other_songs_and_untimed_lyrics(wrong):
    assert pick([wrong]) is None


def test_fuller_title_beats_closer_length():
    assert pick([hit(name="Blue"), hit(duration=204)])["track"] == "Blue Kettle"


def test_one_of_several_artists_is_enough():
    assert pick([hit(artist="Somebody, The Testers & Friends")])


@pytest.mark.parametrize("name,artist,title", [
    ("青いやかん", "テスターズ", "テスターズ「青いやかん」Official Video"),
    ("青いやかん (Blue Kettle)", "テスターズ", "テスターズ - 青いやかん"),
    ("नीली केतली", "परीक्षक", "नीली केतली | परीक्षक | Big Label"),
    ("Café Olé", "Béla", "Bela - Cafe Ole"),
])
def test_any_script(name, artist, title):
    assert pick([hit(name=name, artist=artist)], about=title, title=title)


def test_typed_search_must_match_what_was_typed():
    results = [hit(name="Something Unrelated", artist="Nobody"), hit(artist="Testers Tribute", duration=200), hit(duration=260)]
    got = pick(results, about="testers blue kettle", title="testers blue kettle", typed=True)
    assert (got["track"], got["artist"]) == ("Blue Kettle", "The Testers")
    assert pick(results[:1], about="testers blue kettle", title="testers blue kettle", typed=True) is None


def test_find_reports_nothing_found(monkeypatch):
    monkeypatch.setattr(lyrics, "_search", lambda **_: [])
    with pytest.raises(SourceError, match="No timed lyrics"):
        lyrics.find(video("x"), "", "", "")


def test_find_keeps_the_best_match_and_warns_when_length_differs(monkeypatch):
    answers = iter([[hit(duration=215)]])
    monkeypatch.setattr(lyrics, "_search", lambda **_: next(answers, []))
    got = lyrics.find(video("The Testers - Blue Kettle"), "", "", "")
    assert got["track"] == "Blue Kettle" and got["unsure"] is True
