# Karaoke Box

## [Sing something →](https://karaoke-box-nine.vercel.app)

**Pick a song. The singer disappears, each word lights up as it's sung, and the music plays in your key.**

**Live:** [site](https://karaoke-box-nine.vercel.app) — no login, nothing to install, works best in Chrome on a computer

**The public site runs entirely in your browser.** You choose an audio file, and the vocal remover, key finder, key changer and word timer all run on your own machine. The song is never uploaded, because there is no server to upload it to.

**The Mac version takes a YouTube or Spotify link.** A Spotify link only names the song: you pick the matching YouTube version, and Spotify's protected audio is never touched. It also times words more exactly, with a model too big for a web page. [The long version](docs/DETAIL.md).

**Result:** words vs the sound you hear **0 ms** apart, in Safari's and Chrome's engines · words more than 0.3 s early **19% → 4%** · no paid API, no keys

![The karaoke box: a line of words lighting up, a play bar, and a piano for picking the key](docs/karaoke-box.png)

## The problem

Most songs aren't in your key. Karaoke tracks come in whatever key someone recorded them, and only for the songs someone thought to record.

Removing the vocals turned out to be the easy half. The hard half is time. After a jump, Safari's player can report one place in a song while playing another, so a key change halfway through left the words up to **49.5 seconds** out. With that fixed they were still early, because speech models notice a word slightly before it is sung.

## What it does

1. **Split** — Demucs separates the song into drums, pitched instruments and voice.
2. **Find the key** — which notes are heard and which chords are played, compared with all 24 keys. Drums are left out, since they have no key.
3. **Move it** — up to 6 semitones down or 5 up, at the same speed. Drums are left alone, so they don't smear.
4. **Time the words** — line times come from [lrclib.net](https://lrclib.net), which is sent the title and artist. Whisper finds where each line is sung, then on the Mac Meta's MMS aligner places every word by its letters.
5. **Play** — each version starts at an exact moment on the sound hardware's clock, and the words read that same clock. Change key mid-song and you keep your place.

## Result

| Version | Word timing | Typical word | Over 0.3 s early | Within 0.15 s |
|---|---|---|---|---|
| Mac | before | 0.12 s early | 19% | 58% |
| Mac | **now** | **0.02 s early** | **4%** | **90%** |
| Public site | before | 0.12 s early | 17% | 54% |
| Public site | **now** | **0.03 s early** | **12%** | **70%** |

**What each row is measured against matters.** The Mac rows are one song, checked by a second, independent model, and count only the 139 of 339 words that model was sure of. The public rows are 972 words from four songs, checked against the Mac version, so they inherit its mistakes.

The 0 ms is separate: it comes from recording what the page sends to the speakers and finding that moment in the song, from the start, after jumps and after key changes. It doesn't cover delay added by Bluetooth headphones. The songs are copyrighted, so neither they nor the timing runs are in this repo.

**Finding the key**, on 309 chart songs kept aside for grading ([McGill Billboard](https://ddmal.ca/research/The_McGill_Billboard_Project_%28Chord_Analysis_Dataset%29/), 250 major and 59 minor, home notes marked by experts):

| Key finder | Major songs | Minor songs | All |
|---|---|---|---|
| before | 83% | 59% | 78% |
| **now** | 82% | **80%** | **81%** |

It used to expect every minor song to follow classical harmony, so it called "Set Fire to the Rain" C major instead of D minor. **It still gets about 1 song in 5 wrong.** When it isn't sure, it says so and names a second guess; when it is sure, it is right 9 times in 10. "Something off?" under the piano corrects it.

These are the easier songs: the 14% that change key, or aren't clearly major or minor, were left out. The set holds note measurements rather than audio, so the figures test the method, not the whole app.

## Run locally

The Mac version needs Apple Silicon, `uv` and `ffmpeg`. The first run downloads about 1.7 GB of models.

```bash
git clone https://github.com/ishamishra0408/karaoke-box && cd karaoke-box
./run.sh                                 # http://localhost:8765
.venv/bin/python -m pytest -q tests      # 173 tests, no internet
```

The public site is plain files with no build step:

```bash
python3 dev.py                           # http://localhost:8770
node --test tests/web/*.test.mjs         # 32 tests, Node 22
```

Publishing it, and rebuilding the model: [`web/README.md`](web/README.md).

## Repo map

```
app/       the Mac version's server: links, vocals, key, lyrics, word timing
static/    the Mac version's one page
web/       the public site, with its model and libraries
tools/     rebuilds web/model and web/vendor
tests/     Python tests, and tests/web for the browser code
docs/      the long version
```

Use songs you have the right to use; YouTube's terms restrict downloading.

Built by Isha Mishra, with Claude Code. MIT for the code here. The libraries and models keep their own licences: Pedalboard is GPLv3, and the MMS aligner is CC BY-NC 4.0, non-commercial only ([`LICENSE`](LICENSE), [`web/vendor/LICENSES.txt`](web/vendor/LICENSES.txt)).
