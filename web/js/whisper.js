// Whisper "base" as the model words.js needs: it hears audio and shows where each token was.
export const SOURCE = "https://huggingface.co/onnx-community/whisper-base_timestamped/resolve/608c49e61301901684bc36cac8f74b95ff6b5a8e/";
export const FILES = ["onnx/encoder_model_quantized.onnx", "onnx/decoder_model_quantized.onnx", "tokenizer.json", "generation_config.json"];
const START = 50258, TRANSCRIBE = 50359, NO_TIMES = 50363, END = 50257;

/** Text -> token numbers (byte-level BPE, as in GPT-2). */
export function tokenizer({ model: { vocab, merges } }) {
  const rank = new Map(merges.map((m, i) => [Array.isArray(m) ? m.join(" ") : m, i]));
  const letters = []; let extra = 256;
  for (let b = 0; b < 256; b++) letters[b] = String.fromCharCode((b > 32 && b < 127) || (b > 160 && b !== 173) ? b : extra++);
  const split = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu, bytes = new TextEncoder();
  return text => (text.match(split) ?? []).flatMap(part => {
    let word = [...bytes.encode(part)].map(b => letters[b]);
    while (word.length > 1) {
      let best = Infinity, at = -1;
      for (let i = 0; i < word.length - 1; i++) { const r = rank.get(word[i] + " " + word[i + 1]); if (r < best) { best = r; at = i; } }
      if (at < 0) break;
      word.splice(at, 2, word[at] + word[at + 1]);
    }
    return word.map(w => vocab[w]).filter(id => id !== undefined);
  });
}

/** `ort` is ONNX Runtime; `files` holds the contents of FILES in order. */
export async function whisper(ort, files, options = {}) {
  const [encoder, decoder] = [await ort.InferenceSession.create(files[0], options), await ort.InferenceSession.create(files[1], options)];
  const text = f => JSON.parse(new TextDecoder().decode(f)), config = text(files[3]);
  const languages = Object.values(config.lang_to_id), layers = [...new Set(config.alignment_heads.map(h => h[0]))];
  const ids = tokens => new ort.Tensor("int64", BigInt64Array.from(tokens, BigInt), [1, tokens.length]);
  return {
    encode: tokenizer(text(files[2])),
    hear: async mel => (await encoder.run({ input_features: new ort.Tensor("float32", mel, [1, 80, 3000]) })).last_hidden_state,
    language: async heard => {
      const { logits } = await decoder.run({ input_ids: ids([START]), encoder_hidden_states: heard }, ["logits"]);
      return languages.reduce((a, b) => logits.data[b] > logits.data[a] ? b : a);
    },
    attend: async (heard, language, tokens) => {
      const all = [START, language, TRANSCRIBE, NO_TIMES, ...tokens, END];
      const out = await decoder.run({ input_ids: ids(all), encoder_hidden_states: heard }, layers.map(l => `cross_attentions.${l}`));
      const heads = config.alignment_heads.map(([layer, head]) => {
        const { data, dims: [, , rows, width] } = out[`cross_attentions.${layer}`];
        return data.subarray(head * rows * width, (head + 1) * rows * width);
      });
      return { heads, skip: 3, width: 1500 };
    },
    close: () => Promise.all([encoder.release(), decoder.release()]),
  };
}
