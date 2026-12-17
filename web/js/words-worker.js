// Times each word of the lyrics, away from the player so it never stutters.
import { align } from "./words.js";
import { whisper, SOURCE, FILES } from "./whisper.js";
import { fetchAll, forget, runtime, serve } from "./models.js";

const SIZES = [23_159_167, 53_362_551, 2_480_466, 3_832];
let model = null;

serve({
  async align({ voice, lines }, step) {
    model ??= (async () => {
      const wanted = FILES.map((f, i) => ({ url: SOURCE + f, size: SIZES[i] }));
      const files = await fetchAll(wanted, progress => step({ stage: "model", progress })), ort = await runtime();
      try { return await whisper(ort, files, { executionProviders: ["wasm"] }); } catch (err) { await forget(wanted); throw err; }
    })().catch(err => { model = null; throw err; });
    return { result: await align(voice, lines, await model, progress => step({ stage: "words", progress })) };
  },
});
