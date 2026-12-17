// Copies the third-party code the public website needs into web/vendor.
// Run from the tools folder after `npm install`: node vendor.mjs
import { build } from "esbuild";
import fs from "node:fs";

const from = "node_modules/", to = "../web/vendor/";
fs.rmSync(to, { recursive: true, force: true });
fs.mkdirSync(to, { recursive: true });

for (const file of ["ort.webgpu.bundle.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm"])
  fs.copyFileSync(`${from}onnxruntime-web/dist/${file}`, to + file);

// Signalsmith Stretch ships as a live audio node. We only want the engine inside it.
const stretch = fs.readFileSync(from + "signalsmith-stretch/SignalsmithStretch.mjs", "utf8");
const end = stretch.indexOf("function registerWorkletProcessor");
if (end < 0) throw new Error("signalsmith-stretch has changed; check this script");
fs.writeFileSync(to + "stretch.mjs", stretch.slice(0, end) + "\nexport default SignalsmithStretch;\n");

const used = new Set(["onnxruntime-web", "signalsmith-stretch"]);       // every package that ends up on the site
async function bundle(contents, outfile) {
  const { metafile } = await build({ stdin: { contents, resolveDir: "." }, bundle: true, minify: true, format: "esm", target: "es2022", outfile: to + outfile, logLevel: "warning", metafile: true });
  for (const path of Object.keys(metafile.inputs)) { const m = path.match(/.*node_modules\/((?:@[^/]+\/)?[^/]+)/); if (m) used.add(m[1]); }
}
await bundle(`export { parseBlob } from "music-metadata";`, "tags.mjs");
await bundle(`export { createEncoder } from "wasm-media-encoders";`, "mp3.mjs");
fs.copyFileSync(from + "wasm-media-encoders/wasm/mp3.wasm", to + "mp3.wasm");

// Licences. `licences/` holds the texts that don't come inside the packages themselves.
let notes = "Third-party code and models used by this website.\n";
const add = (name, text) => { if (!text?.trim()) throw new Error("No licence text for " + name); notes += `\n\n==== ${name} ====\n${text.trim()}\n`; };
const kept = name => fs.readFileSync(`licences/${name}.txt`, "utf8");
for (const name of [...used].sort()) {
  const info = JSON.parse(fs.readFileSync(`${from}${name}/package.json`));
  const file = ["LICENSE", "LICENSE.txt", "LICENSE.md"].find(f => fs.existsSync(`${from}${name}/${f}`));
  add(`${name} ${info.version} (${info.license})`, file ? fs.readFileSync(`${from}${name}/${file}`, "utf8") : kept(name));
}
add("LAME (LGPL), compiled into mp3.wasm by wasm-media-encoders", "Source: https://lame.sourceforge.io and https://github.com/arseneyr/wasm-media-encoders\n\n" + kept("lame"));
add("Demucs, htdemucs model (MIT), converted to ONNX", "Source: https://github.com/facebookresearch/demucs\n\n" + kept("demucs"));
add("Whisper base model (MIT), downloaded from Hugging Face", "Source: https://github.com/openai/whisper and https://huggingface.co/onnx-community/whisper-base_timestamped\n\n" + kept("whisper"));
fs.writeFileSync(to + "LICENSES.txt", notes);
