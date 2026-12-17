// Downloads big files once and keeps them in the browser for next time.
const STORE = "karaoke-models-1";

/** Throw away saved copies, so the next try downloads them again. */
export async function forget(files) {
  try { const store = await caches.open(STORE); for (const { url } of files) await store.delete(url); } catch { /* nothing saved */ }
}

/** Fetch `files` [{ url, size }] -> [Uint8Array], reporting overall progress from 0 to 1. `size` must be exact. */
export async function fetchAll(files, onProgress = () => {}) {
  const total = files.reduce((n, f) => n + f.size, 0), had = files.map(() => 0);
  let store = null;
  try { store = await caches.open(STORE); } catch { /* private window: download each time */ }
  const report = () => onProgress(Math.min(1, had.reduce((a, b) => a + b) / total));
  return Promise.all(files.map(async ({ url, size }, i) => {
    const saved = await store?.match(url).catch(() => null);
    if (saved) {
      const data = new Uint8Array(await saved.arrayBuffer());
      if (data.length === size) { had[i] = size; report(); return data; }
      await store.delete(url);
    }
    const parts = []; let length = 0;
    try {
      const res = await fetch(url);
      if (!res.ok) throw 0;
      for (const reader = res.body.getReader();;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value); length += value.length; had[i] = Math.min(size, length); report();
      }
      if (length !== size) throw 0;       // cut short, or an error page in its place
    } catch { throw Object.assign(new Error("The download didn't finish. Check your connection and try again."), { friendly: true }); }
    const data = new Uint8Array(length); let at = 0;
    for (const p of parts) { data.set(p, at); at += p.length; }
    save(store, url, data);
    return data;
  }));
}

async function save(store, url, data) {
  try {
    const path = u => u.split("?")[0];
    for (const old of await store.keys()) if (path(old.url) === path(url) && old.url !== url) await store.delete(old);   // earlier version
    await store.put(url, new Response(data));
  } catch { /* no room or no storage: just download again next time */ }
}

/** ONNX Runtime, set up to find its own files. */
export async function runtime() {
  const ort = await import("../vendor/ort.webgpu.bundle.min.mjs");
  ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
  ort.env.logLevel = "error";
  return ort;
}

/** Answers { id, type, ...rest } messages with { id, result } or { id, error }. */
export function serve(handlers) {
  self.onmessage = async ({ data: { id, type, ...rest } }) => {
    try {
      const { result, transfer = [] } = await handlers[type](rest, step => self.postMessage({ id, step }));
      self.postMessage({ id, result }, transfer);
    } catch (err) {
      console.error(err);
      self.postMessage({ id, error: err.friendly ? err.message : "" });
    }
  };
}
