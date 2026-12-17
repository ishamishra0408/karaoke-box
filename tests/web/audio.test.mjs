import assert from "node:assert/strict";
import { test } from "node:test";
import { detectKey } from "../../web/js/key.js";
import { PIECE, separate } from "../../web/js/separate.js";
import { shift } from "../../web/js/shift.js";

const SR = 44100;
const noise = (n, seed) => {
  let x = seed;
  const hiss = Float32Array.from({ length: n + 4 }, () => { x = (x * 1103515245 + 12345) % 2147483648; return x / 2147483648 * 0.4 - 0.2; });
  return Float32Array.from({ length: n }, (_, i) => (hiss[i] + 4 * hiss[i + 1] + 6 * hiss[i + 2] + 4 * hiss[i + 3] + hiss[i + 4]) / 16);   // Demucs ignores the very top frequency
};
const gap = (a, b, from = 0, to = b.length) => { let e = 0, p = 0; for (let i = from; i < to; i++) { e += (a[i] - b[i]) ** 2; p += b[i] ** 2; } return 10 * Math.log10(e / p); };

// Stand-in networks. `x` is the scaled spectrogram and `xt` the scaled sound.
const size = 2048 * 336;
const viaSound = (x, xt) => { const t = new Float32Array(8 * PIECE); t.set(xt, 6 * PIECE); return { f: new Float32Array(16 * size), t }; };
const viaSpectrum = x => { const f = new Float32Array(16 * size); f.set(x, 12 * size); return { f, t: new Float32Array(8 * PIECE) }; };

for (const [name, net] of [["sound", viaSound], ["spectrogram", viaSpectrum]])
  for (const n of [PIECE * 2 + 1234, SR * 5 + 1])
    test(`audio passed through the ${name} path of the voice comes back unchanged (${n} samples)`, async () => {
      const left = noise(n, 1), right = noise(n, 2), steps = [];
      const { voice } = await separate(async (x, xt) => net(x, xt), [left, right], p => steps.push(p));
      assert.equal(voice[0].length, n);
      // Demucs leaves out the spectrogram's outermost steps, so the first and last 2,048 samples differ.
      const from = 2048, to = n - 2048;
      assert.ok(gap(voice[0], left, from, to) < -60, `left ${gap(voice[0], left, from, to)}`);
      assert.ok(gap(voice[1], right, from, to) < -60, `right ${gap(voice[1], right, from, to)}`);
      assert.equal(steps.at(-1), 1);
    });

const tone = (hz, seconds) => Float32Array.from({ length: SR * seconds }, (_, i) => [1, .5, .25].reduce((a, v, h) => a + v * Math.sin(2 * Math.PI * hz * (h + 1) * i / SR), 0) * 0.1);
const chord = (notes, seconds) => notes.map(n => tone(440 * 2 ** ((n - 69) / 12), seconds)).reduce((a, b) => a.map((v, i) => v + b[i]));
const song = chords => { const parts = chords.map(c => chord(c, 1)), out = new Float32Array(parts.length * SR); parts.forEach((p, i) => out.set(p, i * SR)); return [out, out]; };
const major = r => [r, r + 4, r + 7], minor = r => [r, r + 3, r + 7];

for (const tonic of [0, 3, 7, 10]) {
  const c = 48 + tonic;
  test(`finds major and minor keys on note ${tonic}`, () => {
    const a = detectKey(song([major(c), major(c + 5), major(c + 7), major(c), minor(c + 9), major(c + 5), major(c + 7), major(c)]));
    assert.deepEqual([a.tonic, a.mode], [tonic, "major"]);
    const b = detectKey(song([minor(c), minor(c + 5), major(c + 7), minor(c), major(c + 8), minor(c + 5), major(c + 7), minor(c)]));
    assert.deepEqual([b.tonic, b.mode], [tonic, "minor"]);
  });
}
for (const tonic of [0, 2, 5, 9])
  test(`finds pop keys, where minor has the plain 7th, on note ${tonic}`, () => {
    const c = 48 + tonic, twice = x => [...x, ...x];
    const a = detectKey(song([minor(c), major(c + 10), major(c + 8), major(c + 10), minor(c), major(c + 10), major(c + 8), minor(c)]));
    assert.deepEqual([a.tonic, a.mode], [tonic, "minor"]);
    const b = detectKey(song(twice([major(c), minor(c + 9), minor(c + 2), major(c + 7)])));
    assert.deepEqual([b.tonic, b.mode], [tonic, "major"]);
  });
test("a single chord still gets a key", () => { const key = detectKey(song([major(60)])); assert.deepEqual([key.tonic, key.mode], [0, "major"]); });
test("one held note is never sure", () => { const note = tone(220, 10); assert.equal(detectKey([note, note]).sure, false); });
test("silence has no key", () => assert.equal(detectKey([new Float32Array(SR * 6), new Float32Array(SR * 6)]), null));

// 40 plucked notes, so both pitch and timing can be measured.
const plucks = () => { const x = new Float32Array(SR * 22), at = []; for (let k = 0; k < 40; k++) { const a = Math.round((1 + k / 2) * SR); at.push(a); for (let i = 0; i < 0.35 * SR; i++) x[a + i] += 0.4 * Math.min(1, i / 60) * Math.exp(-i / SR * 9) * Math.sin(2 * Math.PI * 261.63 * i / SR); } return [x, at]; };
const onset = (y, a) => { let top = 0; for (let i = a; i < a + 8000; i++) top = Math.max(top, Math.abs(y[i])); let i = a - 4000; while (Math.abs(y[i]) < 0.35 * top) i++; return i; };
const cents = (y, a) => { let best = 0, found = 0; for (let c = -700; c <= 700; c += 2) { const w = 2 * Math.PI * 261.63 * 2 ** (c / 1200) / SR; let re = 0, im = 0; for (let i = 0; i < 8000; i++) { const v = y[a + 1500 + i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / 8000)); re += v * Math.cos(w * i); im += v * Math.sin(w * i); } if (re * re + im * im > best) { best = re * re + im * im; found = c; } } return found; };

test("every key lands on pitch and stays in time with the drums", async () => {
  const [x, at] = plucks();
  for (let s = -6; s <= 5; s++) {
    const [y, z] = await shift([x, x], s);
    assert.equal(y.length, x.length); assert.equal(z.length, x.length);
    assert.ok(Math.abs(cents(y, at[20]) - 100 * s) <= 12, `${s}: ${cents(y, at[20])} cents`);
    for (const a of [at[2], at[20], at[38]]) assert.ok(Math.abs(onset(y, a) - onset(x, a)) < 0.004 * SR, `${s}: ${(onset(y, a) - onset(x, a)) / SR * 1000} ms`);
  }
});
test("a key nobody wants any more is dropped", async () => assert.equal(await shift([noise(SR * 30, 1), noise(SR * 30, 2)], 2, () => false), null));
