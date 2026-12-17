// Splits a stereo song into drums, everything else with a pitch, and the voice.
// Runs Demucs (htdemucs). The network is web/model/htdemucs.onnx; the spectrogram
// work around it is done here, matching demucs.htdemucs and demucs.apply.
import { FFT, hann } from "./fft.js";

export const SR = 44100;
export const PIECE = 343980;            // 7.8 s, the length the network was trained on
const NFFT = 4096, HOP = 1024, BINS = 2048, FRAMES = 336, EDGE = 1536;
const STRIDE = Math.floor(0.75 * PIECE);

const fft = new FFT(NFFT), win = hann(NFFT);
const re = new Float64Array(NFFT), im = new Float64Array(NFFT);

function stats(...channels) {
  let n = 0, sum = 0, sq = 0;
  for (const c of channels) { n += c.length; for (let i = 0; i < c.length; i++) sum += c[i]; }
  const mean = sum / n;
  for (const c of channels) for (let i = 0; i < c.length; i++) sq += (c[i] - mean) ** 2;
  return [mean, Math.sqrt(sq / (n - 1))];
}

// Left and right go through one complex FFT as its real and imaginary parts.
function spectrogram(left, right) {
  const out = new Float32Array(4 * BINS * FRAMES), scale = 0.5 / Math.sqrt(NFFT);
  const at = i => i < 0 ? -i : i >= PIECE ? 2 * PIECE - 2 - i : i;    // mirrored edges
  for (let f = 0; f < FRAMES; f++) {
    const start = f * HOP - EDGE;
    for (let i = 0; i < NFFT; i++) { const j = at(start + i); re[i] = left[j] * win[i]; im[i] = right[j] * win[i]; }
    fft.run(re, im);
    for (let k = 0; k < BINS; k++) {
      const m = (NFFT - k) % NFFT, o = k * FRAMES + f;
      out[o] = (re[k] + re[m]) * scale;
      out[BINS * FRAMES + o] = (im[k] - im[m]) * scale;
      out[2 * BINS * FRAMES + o] = (im[k] + im[m]) * scale;
      out[3 * BINS * FRAMES + o] = (re[m] - re[k]) * scale;
    }
  }
  return out;
}

// `get(channel, o)` reads one spectrogram value; channels are left re/im, right re/im.
function inverse(get, left, right) {
  const scale = 1 / Math.sqrt(NFFT) / 1.5;      // 1.5: how much the squared windows add up to
  for (let f = 0; f < FRAMES; f++) {
    re.fill(0); im.fill(0);
    for (let k = 0; k < BINS; k++) {
      const o = k * FRAMES + f, m = NFFT - k;
      const a = get(0, o), b = k ? get(1, o) : 0, c = get(2, o), d = k ? get(3, o) : 0;
      re[k] = a - d; im[k] = b + c;
      if (k) { re[m] = a + d; im[m] = c - b; }
    }
    fft.run(im, re);
    const start = f * HOP - EDGE;
    for (let i = Math.max(0, -start), end = Math.min(NFFT, PIECE - start); i < end; i++) {
      const w = win[i] * scale;
      left[start + i] += re[i] * w; right[start + i] += im[i] * w;
    }
  }
}

/** Hand one 7.8 s stereo piece to the network. Returns how to finish it once the network is done. */
function begin(run, left, right) {
  const mag = spectrogram(left, right);
  const [m, s] = stats(mag), [mt, st] = stats(left, right);
  for (let i = 0; i < mag.length; i++) mag[i] = (mag[i] - m) / (1e-5 + s);
  const wave = new Float32Array(2 * PIECE);
  for (let i = 0; i < PIECE; i++) { wave[i] = (left[i] - mt) / (1e-5 + st); wave[PIECE + i] = (right[i] - mt) / (1e-5 + st); }
  return { heard: run(mag, wave), m, s, mt, st };
}

/** The network's answer -> { drums, tonal, voice }, each [left, right]. */
function finish({ f, t }, { m, s, mt, st }) {
  const block = BINS * FRAMES, out = {};
  // The network's order is drums, bass, other, vocals.
  for (const [name, sources] of [["drums", [0]], ["tonal", [1, 2]], ["voice", [3]]]) {
    const pair = [new Float32Array(PIECE), new Float32Array(PIECE)], [a, b] = sources, n = sources.length;
    const at = (src, ch) => (src * 4 + ch) * block;
    inverse(n === 1 ? (ch, o) => f[at(a, ch) + o] * s + m : (ch, o) => (f[at(a, ch) + o] + f[at(b, ch) + o]) * s + 2 * m, ...pair);
    for (const src of sources) for (let ch = 0; ch < 2; ch++) {
      const from = (src * 2 + ch) * PIECE, to = pair[ch];
      for (let i = 0; i < PIECE; i++) to[i] += t[from + i] * st + mt;
    }
    out[name] = pair;
  }
  return out;
}

/** `run(x, xt)` runs the network. Returns { drums, tonal, voice }, each [left, right]. */
export async function separate(run, [left, right], onProgress = () => {}) {
  const n = left.length, total = Math.ceil(n / STRIDE);
  const mono = new Float32Array(n);
  for (let i = 0; i < n; i++) mono[i] = (left[i] + right[i]) / 2;
  let [mean, std] = stats(mono); std += 1e-8;
  const out = {}, weight = new Float32Array(n);
  for (const name of ["drums", "tonal", "voice"]) out[name] = [new Float32Array(n), new Float32Array(n)];

  const place = k => { const from = k * STRIDE, size = Math.min(PIECE, n - from); return { from, size, before: Math.floor((PIECE - size) / 2) }; };
  const start = k => {
    const { from, before } = place(k);
    const cut = ch => {     // short last piece: centred, with the real audio either side of it
      const x = new Float32Array(PIECE);
      for (let i = 0; i < PIECE; i++) { const j = from - before + i; if (j >= 0 && j < n) x[i] = (ch[j] - mean) / std; }
      return x;
    };
    return begin(run, cut(left), cut(right));
  };

  for (let k = 0, next = start(0); k < total; k++) {
    const job = next, answer = await job.heard, { from, size, before } = place(k);
    if (k + 1 < total) next = start(k + 1);       // the graphics chip works on this while we finish the last one
    const parts = finish(answer, job);
    for (let i = 0; i < size; i++) {
      const w = Math.min(i + 1, PIECE - i) / (PIECE / 2);      // fade pieces into each other
      weight[from + i] += w;
      for (const name in out) { out[name][0][from + i] += w * parts[name][0][before + i]; out[name][1][from + i] += w * parts[name][1][before + i]; }
    }
    onProgress((k + 1) / total);
  }
  for (const name in out) {
    const extra = name === "tonal" ? 2 * mean : mean;
    for (const ch of out[name]) for (let i = 0; i < n; i++) ch[i] = ch[i] / weight[i] * std + extra;
  }
  return out;
}
