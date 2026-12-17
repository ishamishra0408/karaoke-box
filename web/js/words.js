// Works out when each word is sung, by matching known lyrics to the isolated voice.
//
// The speech model (Whisper) isn't asked what the words are, as the lyrics already say;
// only when each one happens. Lines are handled in groups of up to 25 seconds.
import { FFT } from "./fft.js";

export const RATE = 16000;
const STEP = RATE / 100;
const SPAN = 25;         // seconds of audio per group; the model hears at most 30
const LEAD = 1;          // listen a little before a line's listed time, as it may be early
const EARLY = 0.6;       // listed line times are this close to the real start
const ENOUGH = 2 / 3;    // share of lines that must match before any word times are used
const LATE = 0.1;         // the model notices words this much before they are sung
const TRUST = 2;         // a word this far outside its line's slot is a bad match

const round = x => Math.round(x * 100) / 100;

/* ---------- audio ---------- */

/** 44,100 Hz -> 16,000 Hz. */
export function toVoiceRate(x) {
  const up = 160, down = 441, cut = up / down * 0.95, half = 32;
  const table = Array.from({ length: up }, (_, p) => {
    const h = new Float32Array(2 * half + 1); let sum = 0;
    for (let i = -half; i <= half; i++) {
      const d = i - p / up, a = Math.PI * d * cut;
      sum += h[i + half] = (Math.abs(a) < 1e-9 ? 1 : Math.sin(a) / a) * Math.max(0, Math.cos(Math.PI / 2 * Math.min(1, Math.abs(d) / (half + 1)))) ** 2;
    }
    return h.map(v => v / sum);
  });
  const out = new Float32Array(Math.floor(x.length * up / down));
  for (let i = 0; i < out.length; i++) {
    const at = i * down, c = Math.floor(at / up), h = table[at % up];
    let v = 0;
    for (let j = Math.max(-half, -c), end = Math.min(half, x.length - 1 - c); j <= end; j++) v += x[c + j] * h[j + half];
    out[i] = v;
  }
  return out;
}

const NFFT = 400, MELS = 80, BINS = 201, FRAMES = 3000;
const filters = (() => {
  const hz = m => m < 15 ? m * 200 / 3 : 1000 * Math.exp(Math.log(6.4) / 27 * (m - 15));
  const edge = Array.from({ length: MELS + 2 }, (_, i) => hz(45.245640471924965 * i / (MELS + 1)));
  return Array.from({ length: MELS }, (_, i) => {
    const [a, b, c] = edge.slice(i, i + 3);
    return Float64Array.from({ length: BINS }, (_, k) => { const f = k * RATE / NFFT; return Math.max(0, Math.min((f - a) / (b - a), (c - f) / (c - b))) * 2 / (c - a); });
  });
})();

/** The spectrogram Whisper expects: 80 bands x 3000 steps of 10 ms. */
export function melSpectrogram(x) {
  const steps = Math.min(FRAMES, 1 + Math.floor((x.length + 160) / 160) - 1), n = x.length + 160, half = NFFT / 2;
  const out = new Float32Array(MELS * FRAMES), power = new Float64Array(BINS);
  const win = Float64Array.from({ length: NFFT }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / NFFT));
  const cos = Float64Array.from({ length: NFFT }, (_, i) => Math.cos(2 * Math.PI * i / NFFT)), sin = Float64Array.from({ length: NFFT }, (_, i) => Math.sin(2 * Math.PI * i / NFFT));
  const fft = new FFT(16), re = Array.from({ length: 25 }, () => new Float64Array(16)), im = Array.from({ length: 25 }, () => new Float64Array(16));
  const at = i => { const j = i < 0 ? -i : i >= n ? 2 * n - 2 - i : i; return j < x.length ? x[j] : 0; };
  let top = -Infinity;
  for (let f = 0; f < steps; f++) {
    for (let r = 0; r < 25; r++) {        // 400 = 25 x 16
      for (let m = 0; m < 16; m++) { const i = 25 * m + r; re[r][m] = at(f * 160 - half + i) * win[i]; im[r][m] = 0; }
      fft.run(re[r], im[r]);
    }
    for (let k = 0; k < BINS; k++) {
      let a = 0, b = 0;
      for (let r = 0; r < 25; r++) { const w = r * k % NFFT, p = re[r][k & 15], q = im[r][k & 15]; a += p * cos[w] + q * sin[w]; b += q * cos[w] - p * sin[w]; }
      power[k] = a * a + b * b;
    }
    for (let m = 0; m < MELS; m++) {
      let v = 0; const h = filters[m];
      for (let k = 0; k < BINS; k++) v += h[k] * power[k];
      v = Math.log10(Math.max(v, 1e-10)); top = Math.max(top, v); out[m * FRAMES + f] = v;
    }
  }
  for (let m = 0; m < MELS; m++) for (let f = 0; f < steps; f++) out[m * FRAMES + f] = (Math.max(out[m * FRAMES + f], top - 8) + 4) / 4;
  return { mel: out, steps };             // steps past the end stay 0, like the original's padding
}

/** 1 for each 10 ms step with singing in it. */
function loudSteps(voice) {
  const n = Math.floor(voice.length / STEP), level = new Float64Array(n), smooth = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (let j = i * STEP; j < (i + 1) * STEP; j++) s += voice[j] ** 2; level[i] = Math.sqrt(s / STEP); }
  for (let i = 0; i < n; i++) for (let d = -2; d <= 2; d++) smooth[i] += (level[i + d] ?? 0) / 5;
  const high = Float64Array.from(smooth).sort()[Math.floor(0.95 * (n - 1))] ?? 0;
  return Uint8Array.from(smooth, v => v > 0.1 * high ? 1 : 0);
}

/* ---------- lines, groups and words ---------- */

/** Split sung lines into { start, end, members }, each short enough for the model. */
export function groupLines(lines, length) {
  const out = [];
  lines.forEach((l, i) => {
    // A line with a translation under it can't be matched; it stays whole.
    if (!l.text || l.text.includes("\n") || l.t >= length) return;
    // A line ends where the next entry starts, but nobody sings one line for over 12 s.
    const end = Math.min(lines[i + 1]?.t ?? length, l.t + 12, length), last = out.at(-1);
    if (last && end - last.start <= SPAN && l.t - last.end < 4) { last.end = end; last.members.push(i); }
    else out.push({ start: l.t, end, members: [i] });
  });
  return out;
}

const SPACELESS = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}\p{Script=Lao}\p{Script=Myanmar}\p{Script=Khmer}]/u;

/** "Oh, my love" -> ["Oh,", " my", " love"]. Joined together they give the line back. */
export function splitWords(text) {
  const out = [];
  text.trim().split(/\s+/).forEach((chunk, i) => {
    const parts = SPACELESS.test(chunk) && Intl.Segmenter ? [...new Intl.Segmenter(undefined, { granularity: "word" }).segment(chunk)].map(s => s.segment) : [chunk];
    parts.forEach((part, j) => {
      const word = (i && !j ? " " : "") + part;
      if (out.length && !/[\p{L}\p{N}]/u.test(part)) out[out.length - 1] += word;                 // loose punctuation
      else if (out.length && !/[\p{L}\p{N}]/u.test(out.at(-1))) out[out.length - 1] += word;      // an opening quote
      else out.push(word);
    });
  });
  return out;
}

/** Turn a time in the pause-free clip back into seconds of the song. */
function realTime(kept, start, end) {
  const a = Math.min(Math.round(start * 100), kept.length - 1), b = Math.min(kept.length, Math.max(a + 1, Math.floor(end * 100)));
  for (let i = a + 1; i < b; i++) if (kept[i] - kept[i - 1] > 1) {
    // A word that straddles a removed pause starts after it, unless most of it came before.
    if (b - i >= (i - a) / 2) return kept[i] / 100;
    break;
  }
  return kept[a] / 100;
}

/** First words tend to be placed early. Use the voice coming in near the line's listed time. */
function fixFirst(words, listed, onsets) {
  if (words[0][0] >= listed - EARLY) return;
  const limit = Math.min(listed + EARLY, words.length > 1 ? words[1][0] - 0.05 : Infinity);
  const near = onsets.filter(o => o >= listed - EARLY && o <= limit);
  words[0][0] = round(near.length ? near.reduce((a, b) => Math.abs(b - listed) < Math.abs(a - listed) ? b : a) : Math.min(listed, limit));
}

/** Reject a line whose words fall outside its slot. */
function check(words, lines, i, onsets) {
  const listed = lines[i].t, after = lines[i + 1]?.t ?? Infinity;
  fixFirst(words, listed, onsets);
  const at = words.map(w => w[0]);
  if (at.some((t, k) => k && t < at[k - 1]) || at.at(-1) > after + TRUST || (at.length > 1 && at[1] < listed - TRUST)) return null;
  return words;
}

/* ---------- matching tokens to time ---------- */

/** Where each token starts, in 20 ms steps, from how strongly the model attends to each moment. */
export function tokenTimes(heads, rows, skip, width, frames) {
  const score = new Float64Array(rows * frames), line = new Float32Array(7);
  for (const head of heads) {
    const all = skip + rows + 1, smooth = new Float64Array(all * frames);
    for (let r = 0; r < all; r++) for (let f = 0; f < frames; f++) {
      for (let d = -3; d <= 3; d++) { let g = f + d; if (g < 0) g = -g; if (g >= frames) g = 2 * frames - 2 - g; line[d + 3] = head[r * width + Math.max(0, g)]; }
      smooth[r * frames + f] = line.sort()[3];
    }
    for (let f = 0; f < frames; f++) {     // compare tokens with each other at each moment
      let mean = 0, sq = 0;
      for (let r = 0; r < all; r++) mean += smooth[r * frames + f] / all;
      for (let r = 0; r < all; r++) sq += (smooth[r * frames + f] - mean) ** 2;
      const sd = Math.sqrt(sq / all) + 1e-9;
      for (let r = 0; r < rows; r++) score[r * frames + f] += (smooth[(r + skip) * frames + f] - mean) / sd;
    }
  }
  // Best path through tokens and time, both only moving forward.
  const cost = new Float64Array((rows + 1) * (frames + 1)).fill(Infinity), came = new Uint8Array(cost.length), W = frames + 1;
  cost[0] = 0;
  for (let r = 1; r <= rows; r++) for (let f = 1; f <= frames; f++) {
    const both = cost[(r - 1) * W + f - 1], up = cost[(r - 1) * W + f], stay = cost[r * W + f - 1];
    const [c, how] = both < up && both < stay ? [both, 0] : up < both && up < stay ? [up, 1] : [stay, 2];
    cost[r * W + f] = c - score[(r - 1) * frames + f - 1]; came[r * W + f] = how;
  }
  const starts = new Int32Array(rows);
  for (let r = rows, f = frames; r > 0 && f > 0;) { starts[r - 1] = f - 1; const how = came[r * W + f]; if (how !== 2) r--; if (how !== 1) f--; }
  return starts;
}

/**
 * For each line: [[start, word], ...], or null where there is no good match.
 *
 * `model` is { hear(mel), language(heard), attend(heard, language, tokens), encode(text) }.
 * When too few lines match, the lyrics or their times are wrong for this recording, and
 * the ones that did match are luck. Then every line is null.
 */
export async function align(voice, lines, model, onProgress = () => {}) {
  const found = lines.map(() => null), groups = groupLines(lines, voice.length / RATE), loud = loudSteps(voice);
  if (!groups.length || !loud.includes(1)) return found;
  const singing = loud.map((_, i) => { for (let d = -8; d <= 8; d++) if (loud[i + d]) return 1; return 0; });   // keep a little either side
  const onsets = []; loud.forEach((v, i) => { if (i && v && !loud[i - 1]) onsets.push((i - 1) / 100); });

  const fullest = groups.reduce((a, b) => b.members.length > a.members.length ? b : a);
  const language = await model.language(await model.hear(melSpectrogram(voice.subarray(Math.floor(fullest.start * RATE), Math.floor(fullest.end * RATE))).mel));

  for (const [g, { start, end, members }] of groups.entries()) {
    // Pauses confuse the matching, so the model only hears the sung parts.
    const kept = [];
    for (let i = Math.max(0, Math.floor((start - LEAD) * 100)); i < Math.min(singing.length, Math.floor((end + 0.5) * 100)); i++) if (singing[i]) kept.push(i);
    const words = members.flatMap(i => splitWords(lines[i].text).map(text => ({ line: i, text, tokens: model.encode(" " + text.trim()) }))).filter(w => w.tokens.length);
    const tokens = words.flatMap(w => w.tokens);
    if (kept.length >= 20 && tokens.length && tokens.length <= 400) {
      const clip = new Float32Array(kept.length * STEP);
      kept.forEach((k, i) => clip.set(voice.subarray(k * STEP, (k + 1) * STEP), i * STEP));
      const { mel, steps } = melSpectrogram(clip);
      const { heads, skip, width } = await model.attend(await model.hear(mel), language, tokens);
      const starts = tokenTimes(heads, tokens.length + 1, skip, width, Math.min(width, steps >> 1));
      let used = 0;
      const got = new Map(members.map(i => [i, []]));
      for (const w of words) {
        const a = starts[used] / 50, b = starts[used += w.tokens.length] / 50;
        got.get(w.line).push([round(realTime(kept, a, b) + LATE), w.text]);
      }
      for (const [i, row] of got) if (row.length) found[i] = check(row, lines, i, onsets);
    }
    onProgress((g + 1) / groups.length);
  }
  const tried = groups.reduce((n, x) => n + x.members.length, 0);
  return found.filter(Boolean).length >= ENOUGH * tried ? found : lines.map(() => null);
}
