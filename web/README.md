# Karaoke Box, public website

Visitors choose an audio file. The vocals come out, each word lights up as it's sung, and the song plays in the key they pick. Everything runs in their browser, so songs are never uploaded and there is no processing server to run. Vercel's free plan includes 100 GB of traffic a month, enough for roughly 1,500 new visitors. Past that, Vercel can pause the site.

## Put it online

    cd web
    vercel login
    vercel deploy --prod

It is a folder of plain files. There is no build step.

## Try it on this computer

    python3 dev.py

Then open http://localhost:8770.

## How it works

| Step | Tool | File |
|---|---|---|
| Remove vocals | Demucs (`htdemucs`) on ONNX Runtime. Uses the graphics chip, or the processor if it can't. Its worker closes when done, to free the memory | `js/vocals-worker.js`, `js/separate.js` |
| Find the key | Same method as the Mac version | `js/key.js` |
| Change the key | Signalsmith Stretch. Drums are left alone | `js/shift.js` |
| Timed lines | lrclib.net. The visitor's browser sends it the song's title and artist, the file's name if it has no tags, or what they type | `js/lyrics.js` |
| Timed words | Whisper (`base`), downloaded from Hugging Face. Rougher than the Mac version, whose 1.2 GB word aligner is too big for a web page | `js/words.js`, `js/whisper.js` |
| Play | Web Audio, so the words follow the sound that is really being heard | `js/player.js` |
| MP3 | LAME | `js/song-worker.js` |

## Good to know

- The first visit downloads about 140 MB: about 64 MB from this site and 80 MB from Hugging Face. The models are then kept in the browser.
- A 3.5-minute song took about 40 seconds on an M4 Mac in a Chromium browser. Without the graphics chip it can take several minutes.
- Songs are not saved. Reloading the page means processing the song again.
- 10 minutes at most per song.

## Change it

`vendor/` and `model/` are generated. To rebuild them:

    cd tools && npm install --ignore-scripts && node node_modules/esbuild/install.js && npm run build
    cd .. && uv pip install --python .venv/bin/python onnx && .venv/bin/python tools/export_model.py

If the model changes, raise the `?v=` number and the size in `js/vocals-worker.js` so browsers fetch the new one.

Tests: `cd tools && npm test`
