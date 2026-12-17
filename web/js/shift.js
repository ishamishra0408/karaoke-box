// Moves audio to another key without changing its speed, using Signalsmith Stretch.
import load from "../vendor/stretch.mjs";

const BLOCK = 8192;
const breathe = () => new Promise(r => setTimeout(r));

/**
 * [left, right] -> new [left, right], `semitones` higher or lower and exactly as long.
 * Gives up and returns null once `wanted()` is false.
 */
export async function shift([left, right], semitones, wanted = () => true, rate = 44100) {
  if (!semitones) return [left, right];
  const m = await load();
  m._main();
  m._presetDefault(2, rate);
  m._setTransposeSemitones(semitones, 8000 / rate);
  m._setFormantSemitones(0, false);
  const at = m._setBuffers(2, BLOCK) / 4, late = m._inputLatency() + m._outputLatency();   // output lags by this much
  const memory = () => new Float32Array(m.exports ? m.exports.memory.buffer : m.HEAP8.buffer);   // it can move, so look each time
  const n = left.length, out = [new Float32Array(n), new Float32Array(n)];
  for (let pos = 0, turn = 1; pos < n + late; pos += BLOCK, turn++) {
    let heap = memory();
    [left, right].forEach((ch, c) => {
      const to = at + BLOCK * c;
      heap.fill(0, to, to + BLOCK); heap.set(ch.subarray(Math.min(pos, n), Math.min(pos + BLOCK, n)), to);
    });
    m._process(BLOCK, BLOCK);
    heap = memory();
    const start = pos - late, skip = Math.max(0, -start), end = Math.min(BLOCK, n - start);
    if (end > skip) out.forEach((ch, c) => { const from = at + BLOCK * (2 + c); ch.set(heap.subarray(from + skip, from + end), start + skip); });
    if (turn % 64 === 0) { await breathe(); if (!wanted()) return null; }      // let a newer request in
  }
  return out;
}
