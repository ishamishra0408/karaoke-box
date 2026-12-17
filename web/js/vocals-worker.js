// Splits one song into drums, pitched parts and voice. The page ends this worker as soon as it
// answers, because that is the only way to give back the memory the network takes.
import { separate, PIECE } from "./separate.js";
import { fetchAll, forget, runtime, serve } from "./models.js";

const MODEL = [{ url: new URL("../model/htdemucs.onnx?v=1", import.meta.url).href, size: 57_850_403 }];

/** A function that runs the network, on the graphics chip if it can and the processor if not. */
async function network(step) {
  const [[bytes], ort] = await Promise.all([fetchAll(MODEL, progress => step({ stage: "model", progress })), runtime()]);
  // "simple" reuses graphics memory between pieces. With the default, Safari keeps piling it up (over 10 GB).
  const open = where => ort.InferenceSession.create(bytes, { executionProviders: [where === "webgpu" ? { name: where, storageBufferCacheMode: "simple" } : where] });
  let where = "wasm", session = null;
  if (await navigator.gpu?.requestAdapter().catch(() => null)) {
    try { session = await open("webgpu"); where = "webgpu"; } catch (err) { console.warn(err); }
  }
  try { session ??= await open("wasm"); } catch (err) { await forget(MODEL); throw err; }
  const once = async (x, xt) => {
    const out = await session.run({ x: new ort.Tensor("float32", x, [1, 4, 2048, 336]), xt: new ort.Tensor("float32", xt, [1, 2, PIECE]) });
    const f = out.f.data, t = out.t.data;
    for (const a of [f, t]) for (let i = 0; i < a.length; i += 99_991) if (!Number.isFinite(a[i])) throw new Error("the network returned no numbers");
    return { f, t };
  };
  return {
    slow: () => where === "wasm",
    run: async (x, xt) => {
      try { return await once(x, xt); }
      catch (err) {
        if (where === "wasm") throw err;
        console.warn(err);      // the graphics chip gave up, so carry on without it
        where = "wasm"; session = await open("wasm");
        return once(x, xt);
      }
    },
    close: () => session.release().catch(() => {}),
  };
}

serve({
  async separate({ left, right }, step) {
    const net = await network(step);
    step({ stage: "separating", progress: 0, slow: net.slow() });
    const parts = await separate(net.run, [left, right], progress => step({ stage: "separating", progress, slow: net.slow() }));
    net.close();
    return { result: parts, transfer: Object.values(parts).flat().map(x => x.buffer) };
  },
});
