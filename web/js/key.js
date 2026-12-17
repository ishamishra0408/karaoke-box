// Finds the key of a song from how much each of the 12 notes is heard and which chords
// are played, compared with all 24 keys. Same method and numbers as app/audio.py.
import { FFT, hann } from "./fft.js";

// Two patterns from classical music (Krumhansl-Kessler, Temperley) and one from modern music
// (Faraldo's "bgate"): pop in a minor key mostly uses the plain 7th, classical the raised one.
const PROFILES = {
  major: [[6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], [1, 0, 0.42, 0, 0.53, 0.37, 0, 0.77, 0, 0.38, 0.21, 0.30]],
  minor: [[6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0], [1, 0, 0.36, 0.39, 0, 0.38, 0, 0.74, 0.27, 0, 0.42, 0.23]],
};
// How much each chord belongs to a key: major chords on each note, then minor chords.
const CHORDS = {
  major: [1, 0, 0, 0, 0, 0.7, 0, 0.7, 0, 0, 0.2, 0, 0, 0, 0.4, 0, 0.3, 0, 0, 0, 0, 0.5, 0, 0],
  minor: [0, 0, 0, 0.5, 0, 0, 0, 0.3, 0.5, 0, 0.6, 0, 1, 0, 0, 0, 0, 0.6, 0, 0.4, 0, 0, 0, 0],
};
const CHORD_WEIGHT = 1.5, SURE = 0.12;
const RATE = 22050, PER_OCTAVE = 36, OCTAVES = 6, LOWEST = 32.7032;   // C1
const HOP = 2048;

/** Low-pass and keep every `by`-th sample. */
export function thin(x, by, taps = 32 * by) {
  const h = new Float64Array(2 * taps + 1);
  let sum = 0;
  for (let i = -taps; i <= taps; i++) {
    const a = Math.PI * i * 0.92 / by;
    sum += h[i + taps] = (i ? Math.sin(a) / a : 1) * (0.5 + 0.5 * Math.cos(Math.PI * i / (taps + 1)));
  }
  const out = new Float32Array(Math.ceil(x.length / by));
  for (let i = 0; i < out.length; i++) {
    const c = i * by, lo = Math.max(0, c - taps), hi = Math.min(x.length - 1, c + taps);
    let v = 0;
    for (let j = lo; j <= hi; j++) v += x[j] * h[j - c + taps];
    out[i] = v / sum;
  }
  return out;
}

/** How far the recording is from concert pitch, in thirds of a semitone (-0.5 to 0.5). */
function tuning(x) {
  const n = 2048, fft = new FFT(n), w = hann(n), re = new Float64Array(n), im = new Float64Array(n), mag = new Float64Array(n / 2 + 1);
  const found = [];
  for (let at = 0; at + n <= x.length; at += 4096) {
    for (let i = 0; i < n; i++) { re[i] = x[at + i] * w[i]; im[i] = 0; }
    fft.run(re, im);
    let top = 0;
    for (let k = 0; k <= n / 2; k++) top = Math.max(top, mag[k] = Math.hypot(re[k], im[k]));
    for (let k = Math.ceil(150 * n / RATE); k * RATE / n < 4000; k++) {
      if (mag[k] <= 0.1 * top || mag[k] <= mag[k - 1] || mag[k] < mag[k + 1]) continue;
      const a = (mag[k + 1] - mag[k - 1]) / 2, b = 2 * mag[k] - mag[k + 1] - mag[k - 1], shift = b ? a / b : 0;
      found.push([(k + shift) * RATE / n, mag[k] + a * shift / 2]);
    }
  }
  if (!found.length) return 0;
  const middle = found.map(f => f[1]).sort((a, b) => a - b)[found.length >> 1], counts = new Uint32Array(100);
  for (const [hz, m] of found) if (m >= middle) {
    let r = (PER_OCTAVE * Math.log2(hz / 27.5)) % 1; if (r >= 0.5) r -= 1;
    counts[Math.min(99, Math.floor((r + 0.5) * 100))]++;
  }
  return counts.indexOf(Math.max(...counts)) / 100 - 0.5;
}

const unit = v => {
  const mean = v.reduce((a, b) => a + b) / v.length, d = v.map(x => x - mean), size = Math.hypot(...d) + 1e-12;
  return d.map(x => x / size);
};

/** Loudness-weighted amount of each note, C to B, about 11 times a second. `x` is mono at 22,050 Hz. */
export function notes(x) {
  const r = 2 ** (2 / PER_OCTAVE), Q = (r + 1) / (r - 1), low = LOWEST * 2 ** (tuning(x) / PER_OCTAVE);
  const frames = 1 + Math.floor(x.length / HOP), chroma = Array.from({ length: frames }, () => new Float64Array(12));
  // Lower octaves use a thinner copy of the audio, so every octave costs the same.
  for (let oct = OCTAVES - 1, y = x, rate = RATE, hop = HOP; oct >= 0; oct--) {
    for (let b = 0; b < PER_OCTAVE; b++) {
      const bin = oct * PER_OCTAVE + b, hz = low * 2 ** (bin / PER_OCTAVE), len = Math.ceil(Q * rate / hz), half = len >> 1;
      const c = new Float64Array(len), s = new Float64Array(len), w = hann(len), gain = 2 / len * Math.sqrt(Q * RATE / hz);
      for (let i = 0; i < len; i++) { const a = 2 * Math.PI * hz / rate * (i - half); c[i] = w[i] * Math.cos(a) * gain; s[i] = w[i] * Math.sin(a) * gain; }
      const note = Math.round(bin / 3) % 12;
      for (let f = 0; f < frames; f++) {
        const at = f * hop - half; let a = 0, d = 0;
        for (let i = Math.max(0, -at), end = Math.min(len, y.length - at); i < end; i++) { a += y[at + i] * c[i]; d += y[at + i] * s[i]; }
        chroma[f][note] += Math.hypot(a, d);
      }
    }
    if (oct) { y = thin(y, 2); rate /= 2; hop /= 2; }
  }
  chroma.forEach((row, f) => {
    const top = Math.max(...row); if (!top) return;
    let power = 0;
    for (let i = Math.max(0, f * HOP - 1024), end = Math.min(x.length, f * HOP + 1024); i < end; i++) power += x[i] ** 2;
    const level = Math.sqrt(power / 2048);
    row.forEach((v, k) => { row[k] = v / top * level; });
  });
  return chroma;
}

const SHAPES = [[0, 4, 7], [0, 3, 7]].flatMap(notes => Array.from({ length: 12 }, (_, root) =>
  unit(Array.from({ length: 12 }, (_, i) => notes.includes((i - root + 12) % 12) ? 1 : 0))));

/** How long each chord lasts, as 12 major then 12 minor. Every half second counts as the
 *  chord that fits it best, with its neighbours smoothing out passing notes. */
function chordsHeard(rows, block = 6) {
  const heard = new Array(24).fill(0), n = Math.floor(rows.length / block), loud = [], fits = [];
  if (n < 3) return heard;
  for (let b = 0; b < n; b++) {
    const sum = new Array(12).fill(0);
    for (let f = b * block; f < (b + 1) * block; f++) rows[f].forEach((v, k) => { sum[k] += v; });
    loud.push(Math.max(...sum));
    const x = unit(sum);
    fits.push(SHAPES.map(shape => shape.reduce((a, v, i) => a + v * x[i], 0)));
  }
  const quiet = 0.05 * loud.reduce((a, b) => a + b) / n;
  for (let b = 0; b < n; b++) {
    if (loud[b] <= quiet) continue;
    const near = fits[b].map((v, c) => v + (fits[b - 1]?.[c] ?? 0) + (fits[b + 1]?.[c] ?? 0));
    heard[near.indexOf(Math.max(...near))]++;
  }
  return heard;
}

/** Best guess plus the runner-up, or null if nothing with a pitch is heard. Pass audio without drums. */
export function detectKey([left, right]) {
  const mono = new Float32Array(left.length); let peak = 0;
  for (let i = 0; i < mono.length; i++) { mono[i] = (left[i] + right[i]) / 2; peak = Math.max(peak, Math.abs(mono[i])); }
  if (peak < 1e-4) return null;
  const rows = notes(thin(mono, 2)), sum = rows.reduce((a, row) => a.map((v, k) => v + row[k]), new Array(12).fill(0));
  const heard = unit(sum), lasted = chordsHeard(rows), chords = unit(lasted.map(Math.sqrt)), scores = [];
  for (const mode in PROFILES) {
    const [old1, old2, modern] = PROFILES[mode].map(unit), add = (a, b) => unit(a.map((v, i) => v + b[i]));
    const profile = add(add(old1, old2), modern), theory = unit(CHORDS[mode]);
    for (let tonic = 0; tonic < 12; tonic++) {
      const note = heard.reduce((a, v, i) => a + v * profile[(i - tonic + 12) % 12], 0);
      const chord = chords.reduce((a, v, i) => a + v * theory[(i % 12 - tonic + 12) % 12 + (i < 12 ? 0 : 12)], 0);
      scores.push({ tonic, mode, score: (note + CHORD_WEIGHT * chord) / (1 + CHORD_WEIGHT) });
    }
  }
  scores.sort((a, b) => b.score - a.score);
  const [one, two] = scores;
  const enough = lasted.filter(Boolean).length > 2;   // one or two chords fit several keys
  return { tonic: one.tonic, mode: one.mode, sure: enough && one.score - two.score > SURE, alt: { tonic: two.tonic, mode: two.mode } };
}
