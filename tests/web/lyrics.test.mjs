// All lyric text here is made up for the tests.
import assert from "node:assert/strict";
import { test } from "node:test";
import { findLyrics, parse, pick, queries, songName } from "../../web/js/lyrics.js";

const LRC = "[ar:Someone]\n[00:10.50]first made up line\n[00:05]<00:05.1>opening <00:05.9>words\n[00:20.00][01:20.00]repeated bit\n[00:30.00]\nno stamp";
const hit = (more = {}) => ({ id: 1, trackName: "Blue Kettle", artistName: "The Testers", duration: 200, syncedLyrics: LRC, ...more });
const choose = (results, about = "The Testers - Blue Kettle", typed = false) => pick(results, 200, about, about, typed);

test("reads timed lyrics", () => {
  assert.deepEqual(parse(LRC), [{ t: 5, text: "opening words" }, { t: 10.5, text: "first made up line" }, { t: 20, text: "repeated bit" }, { t: 30, text: "" }, { t: 80, text: "repeated bit" }]);
  assert.deepEqual(parse(""), []);
  assert.equal(parse("[offset:+500]\n[00:10.00]a b")[0].t, 9.5);
  assert.equal(parse("[offset:-500]\n[00:10.00]a b")[0].t, 10.5);
  assert.deepEqual(parse("[00:10.00]uno dos\n[00:10.00]one two"), [{ t: 10, text: "uno dos\none two" }]);
});

test("long titles get a short search", () => {
  for (const [title, artist, want] of [
    ["The Testers - Blue Kettle (Official Music Video) [HD]", "", "The Testers Blue Kettle"],
    ["Blue Kettle", "The Testers", "The Testers Blue Kettle"],
    ["Neela Ketli Full Song | Some Film | Star One, Star Two | Singer", "Big Label", "Neela Ketli"],
    ["The Testers - Blue Kettle ft. Somebody", "", "The Testers Blue Kettle"],
    ["The Testers - Blue Kettle 320kbps", "", "The Testers Blue Kettle"],
    ["TESTERS (테스터즈) 'Kettle' Official MV", "", "TESTERS Kettle"],
  ]) assert.ok(queries(title, artist).includes(want), `${title}: ${queries(title, artist)}`);
});

test("prefers the right length and a sung version", () => {
  const got = choose([hit({ duration: 230 }), hit({ trackName: "Blue Kettle (Instrumental)" }), hit({ artistName: "The Testers Karaoke" }), hit({ duration: 201 })]);
  assert.equal(got.track, "Blue Kettle"); assert.equal(got.gap, 1);
  assert.equal(choose([hit({ trackName: "Blue" }), hit({ duration: 204 })]).track, "Blue Kettle");
});

test("rejects other songs and lyrics without times", () => {
  for (const wrong of [{ trackName: "Red Teapot" }, { artistName: "Nobody Else" }, { artistName: "The Others" }, { trackName: "Blue", artistName: "The Others" }, { syncedLyrics: null }, { syncedLyrics: "plain words only" }])
    assert.equal(choose([hit(wrong)]), null, JSON.stringify(wrong));
  assert.ok(choose([hit({ artistName: "Somebody, The Testers & Friends" })]));
});

test("matches any script", () => {
  for (const [trackName, artistName, title] of [["青いやかん", "テスターズ", "テスターズ「青いやかん」Official Video"], ["青いやかん (Blue Kettle)", "テスターズ", "テスターズ - 青いやかん"], ["नीली केतली", "परीक्षक", "नीली केतली | परीक्षक | Big Label"], ["Café Olé", "Béla", "Bela - Cafe Ole"]])
    assert.ok(choose([hit({ trackName, artistName })], title), title);
});

test("a typed search must match what was typed", () => {
  const results = [hit({ trackName: "Something Unrelated", artistName: "Nobody" }), hit({ artistName: "Testers Tribute" }), hit({ duration: 260 })];
  assert.equal(choose(results, "testers blue kettle", true).artist, "The Testers");
  assert.equal(choose(results.slice(0, 1), "testers blue kettle", true), null);
});

test("uses the file's tags first, then its name, and warns about a different length", async () => {
  const asked = [], ask = answers => async p => { asked.push(p); return answers.shift() ?? []; };
  const tagged = { title: "Blue Kettle", artist: "The Testers", file: "01 track", seconds: 200 };
  assert.equal((await findLyrics(tagged, "", ask([[hit()]]))).unsure, false);
  assert.deepEqual(asked, [{ track_name: "Blue Kettle", artist_name: "The Testers" }]);
  const named = { title: "", artist: "", file: "The Testers - Blue Kettle", seconds: 200 };
  assert.equal((await findLyrics(named, "", ask([[hit({ duration: 215 })]]))).unsure, true);
  await assert.rejects(findLyrics(named, "", ask([])), /No timed lyrics/);
});

test("song names from file names keep numbers that belong to the title", () => {
  for (const [file, want] of [["7 Years.m4a", "7 Years"], ["03 - Hello.mp3", "Hello"], ["01 Some_Song.flac", "Some Song"], ["12. Title.mp3", "Title"], ["99 Luftballons.mp3", "99 Luftballons"], ["1999.mp3", "1999"], ["22.mp3", "22"]])
    assert.equal(songName(file), want, file);
});
