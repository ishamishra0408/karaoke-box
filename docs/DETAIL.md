# Karaoke Box, the long version

There are two versions. **This page covers the one that runs on your Mac and takes YouTube or Spotify links.** The public website, which takes audio files and runs in the visitor's browser, is in [`web/`](../web/README.md).

Paste a YouTube or Spotify song link. Get the song without vocals, with each word lighting up as it's sung, in the key you pick.

## Start it

    ./run.sh

Then open http://localhost:8765. The first run installs the packages and three audio models (about 80 MB, 460 MB and 1.2 GB). It needs a Mac with Apple Silicon, `uv` and `ffmpeg`.

## Use it from your phone

With [Tailscale](https://tailscale.com) on both devices, signed in to the same account:

    tailscale serve --bg --https=443 http://127.0.0.1:8765

`tailscale serve status` shows the address. Only devices on your Tailscale network can open it. The Mac must be awake with `./run.sh` running. To turn it off: `tailscale serve --https=443 off`

## How it works

| Step | Tool |
|---|---|
| Spotify link → title, artist, length | Spotify's public embed page. Spotify audio is DRM-protected, so you pick a matching YouTube version |
| YouTube link → audio | yt-dlp |
| Remove vocals | Demucs (`htdemucs`) |
| Find the key | librosa chroma + Krumhansl, Temperley and Faraldo key profiles, plus the chords heard |
| Change the key | Rubber Band (via pedalboard). Drums are left unshifted |
| Timed lines | lrclib.net, a free community database. It is sent the song's title and artist, or what you type in the search |
| Timed words | Whisper (`small`, via faster-whisper) finds where each line is sung in the isolated vocals, then Meta's MMS aligner places each word by its letters (Latin script only; other scripts keep Whisper's rougher times). Both run on this computer |

## Limits

- One song at a time, 12 minutes at most. Keys move up to 6 semitones down or 5 up.
- Some songs have no timed lyrics, or slightly wrong ones. Lines light up whole until their words are timed (usually 15 to 30 seconds), and stay that way if the words can't be matched.
- The word aligner's licence (CC BY-NC 4.0) allows non-commercial use only.
- On a phone, the page keeps the screen on while a song plays. Locking the phone stops the music.
- Key detection is wrong for about 1 song in 5, more if the song changes key. Correct it, the words or their timing under "Something off?".
- Tuned drums, such as 808 bass hits, can stay in the old key because drums aren't shifted.
- The last 10 songs stay in `data/`. You can delete that folder whenever no song is being processed; pasting a link again rebuilds it.
- It can be reached only from this computer, and from your own devices if you turn on the private link above. YouTube's terms restrict downloading, so use songs you have the right to copy.
- If YouTube links stop working, update yt-dlp: `uv pip install --python .venv/bin/python -U "yt-dlp[default]"`

`pedalboard` is pinned because the key changer is calibrated to that version. Run the tests after upgrading it.

## Tests

    .venv/bin/python -m pytest -q
