// All lyric text here is made up for the tests.
import assert from "node:assert/strict";
import { test } from "node:test";
import { tokenizer } from "../../web/js/whisper.js";
import { align, groupLines, RATE, splitWords, tokenTimes, toVoiceRate } from "../../web/js/words.js";

test("words join back into the line", () => {
  for (const line of ["Oh, my made up line", "“Quoted words” here", "wait - what", "…so it goes", "नीली केतली गाती है", "青いやかんが歌う"])
    assert.equal(splitWords(line).join(""), line);
  assert.deepEqual(splitWords("wait - what (now)"), ["wait -", " what", " (now)"]);
  assert.ok(splitWords("青いやかんが歌う").length > 1);
});

test("groups are short enough for the model and skip breaks and translations", () => {
  const lines = [0, 5, 10, 15, 20, 25, 60].map(t => ({ t, text: "words" }));
  lines.splice(3, 0, { t: 12, text: "" }, { t: 13, text: "one\ntwo" });
  const groups = groupLines(lines, 70);
  assert.ok(groups.every(g => g.end - g.start <= 25));
  assert.deepEqual(groups.flatMap(g => g.members), [0, 1, 2, 5, 6, 7, 8]);
});

test("16 kHz copy keeps the pitch and drops what it can't hold", () => {
  const wave = hz => Float32Array.from({ length: 44100 }, (_, i) => Math.sin(2 * Math.PI * hz * i / 44100));
  const low = toVoiceRate(wave(1000)), high = toVoiceRate(wave(12000)), size = x => Math.sqrt(x.subarray(500, 15000).reduce((a, v) => a + v * v, 0) / 14500);
  assert.equal(low.length, 16000);
  for (let i = 500; i < 15000; i++) assert.ok(Math.abs(low[i] - Math.sin(2 * Math.PI * 1000 * i / 16000)) < 0.01);
  assert.ok(size(high) < 0.01);
});

test("tokens merge in order of rank, byte by byte", () => {
  const t = tokenizer({ model: { vocab: { "Ġ": 1, a: 2, b: 3, ab: 4, "Ġab": 5, "Ã": 6, "©": 7 }, merges: ["a b", "Ġ ab"] } });
  assert.deepEqual(t(" ab"), [5]); assert.deepEqual(t("ab ab"), [4, 5]); assert.deepEqual(t("é"), [6, 7]);
});

/** A pretend model whose attention sits on the moment each token was sung. */
function pretend(times, length) {
  let next = 0;
  return {
    encode: text => text.trim().split("").slice(0, 2), language: async () => 0, hear: async () => null,
    attend: async (_, __, tokens) => {
      const rows = 3 + tokens.length + 2, head = new Float32Array(rows * 1500).fill(1e-4);
      tokens.forEach((_, i) => { const f = Math.round(times(next++) * 50); for (let d = 0; d < 25; d++) if (f + d >= 0 && f + d < 1500) head[(3 + i) * 1500 + f + d] = 0.1; });
      for (let f = Math.min(1499, length * 50 - 10); f < Math.min(1500, length * 50); f++) head[(3 + tokens.length) * 1500 + f] = 0.1;
      return { heads: [head], skip: 3, width: 1500 };
    },
  };
}
const sung = seconds => Float32Array.from({ length: seconds * RATE }, (_, i) => 0.3 * Math.sin(i / 7));

test("each word gets the time the model heard it", async () => {
  const lines = [{ t: 1, text: "aa bb cc" }, { t: 5, text: "dd ee ff" }, { t: 9, text: "" }];
  const at = i => 1 + Math.floor(i / 6) * 4 + (i % 6) * 0.5;
  const got = await align(sung(12), lines, pretend(at, 12));
  got.slice(0, 2).forEach((line, l) => line.forEach(([t], w) => assert.ok(Math.abs(t - (1 + l * 4 + w)) < 0.15, `${t}`)));
  assert.equal(got[2], null);
});

test("no word times at all when most lines don't fit", async () => {
  const lines = [1, 3, 5, 7].map(t => ({ t, text: "aa bb cc" }));
  assert.ok((await align(sung(20), lines, pretend(i => 14 + i * 0.1, 20))).every(x => x === null));
  assert.ok((await align(new Float32Array(RATE * 12), lines, pretend(i => i, 12))).every(x => x === null));
});

test("token starts only move forward", () => {
  const rows = 6, head = Float32Array.from({ length: 8 * 100 }, (_, i) => (i * 7919 % 101) / 101), t = tokenTimes([head], rows - 1, 2, 100, 100);
  for (let i = 1; i < t.length; i++) assert.ok(t[i] >= t[i - 1]);
});
