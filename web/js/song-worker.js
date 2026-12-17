// Holds one song without its vocals: finds the key, and makes versions in other keys.
import { SR } from "./separate.js";
import { detectKey } from "./key.js";
import { shift } from "./shift.js";
import { toVoiceRate } from "./words.js";
import { serve } from "./models.js";

let tonal, drums, mixed = null, newest = 0;

const problem = message => Object.assign(new Error(message), { friendly: true });

async function mix(semis, wanted) {
  if (mixed?.semis === semis) return mixed.audio;
  // Only the pitched parts move. Drums have no key and smear when shifted.
  const moved = await shift(tonal, semis, wanted);
  if (!moved) return null;
  let peak = 1e-9;
  const audio = moved.map((ch, c) => {
    const d = drums[c], out = new Float32Array(ch.length);
    for (let i = 0; i < out.length; i++) { out[i] = ch[i] + d[i]; peak = Math.max(peak, Math.abs(out[i])); }
    return out;
  });
  const gain = Math.min(1, 0.97 / peak);
  if (gain < 1) for (const ch of audio) for (let i = 0; i < ch.length; i++) ch[i] *= gain;
  mixed = { semis, audio };
  return audio;
}

/** 16-bit copies: half the memory, and no difference anyone can hear. */
function small(audio) {
  return audio.map(ch => {
    const out = new Int16Array(ch.length);
    for (let i = 0; i < out.length; i++) out[i] = Math.round(ch[i] * 32767);
    return out;
  });
}

serve({
  async prepare(parts) {
    ({ tonal, drums } = parts);
    const key = detectKey(tonal);
    if (!key) throw problem("No music with a pitch was heard in this file, so there is no key to find.");
    const [l, r] = parts.voice;
    for (let i = 0; i < l.length; i++) l[i] = (l[i] + r[i]) / 2;
    const voice = toVoiceRate(l);
    return { result: { key, voice }, transfer: [voice.buffer] };
  },
  // Result is null when a newer request came in meanwhile.
  async version({ semis }) {
    const mine = ++newest, audio = await mix(semis, () => mine === newest);
    if (!audio) return { result: null };
    const channels = small(audio);
    return { result: channels, transfer: channels.map(ch => ch.buffer) };
  },
  async mp3({ semis }) {
    const [{ createEncoder }, audio] = [await import("../vendor/mp3.mjs"), await mix(semis)];
    const encoder = await createEncoder("audio/mpeg", new URL("../vendor/mp3.wasm", import.meta.url).href), parts = [];
    encoder.configure({ sampleRate: SR, channels: 2, bitrate: 320 });
    for (let at = 0; at < audio[0].length; at += SR) parts.push(encoder.encode(audio.map(ch => ch.subarray(at, at + SR))).slice());
    parts.push(encoder.finalize().slice());
    return { result: new Blob(parts, { type: "audio/mpeg" }) };
  },
});
