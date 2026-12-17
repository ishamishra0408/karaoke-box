import { findLyrics, songName } from "./lyrics.js";
import { makePlayer } from "./player.js";

const $ = id => document.getElementById(id);
const NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FLATS = { 1: "Db", 3: "Eb", 6: "Gb", 8: "Ab", 10: "Bb" };
const pretty = s => s.replace("#", "♯").replace(/([A-G])b/, "$1♭");
const noteName = i => pretty(NOTES[i]) + (FLATS[i] ? " / " + pretty(FLATS[i]) : "");
const clock = s => Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");

let picks = 0;        // bumps on every file chosen
let run = 0;          // bumps on every new song so stale replies are ignored
let song = null;      // { id, about, voice, tonic, mode, target }
let wanted = null;    // shift the user asked for; may still be in the making
let loaded = null;    // shift that can be heard now
let remover = null;   // worker taking the vocals out; ended as soon as it has
let maker = null;     // worker holding the current song
let wordTimer = null;    // worker timing the words; ended when it has nothing left to do
let timing = 0;          // how many lyrics it's working on
const made = new Map();   // shift -> its sound
const player = makePlayer(44100);

/** A background worker you can ask things: ask(type, data, transfer, onStep) -> result. */
function helper(path) {
  const worker = new Worker(new URL(path, import.meta.url), { type: "module" }), waiting = new Map();
  let n = 0;
  worker.onmessage = ({ data: { id, step, result, error } }) => {
    const ask = waiting.get(id);
    if (step) return ask?.onStep?.(step);
    waiting.delete(id);
    if (error !== undefined) ask?.reject(new Error(error || BROKEN)); else ask?.resolve(result);
  };
  worker.onerror = e => { e.preventDefault(); for (const ask of waiting.values()) ask.reject(new Error(BROKEN)); waiting.clear(); };
  return {
    ask: (type, data, transfer = [], onStep) => new Promise((resolve, reject) => { waiting.set(++n, { resolve, reject, onStep }); worker.postMessage({ id: n, type, ...data }, transfer); }),
    end: () => worker.terminate(),
  };
}
const SAVE = "Download MP3";
const BROKEN = "Your browser couldn't finish this. Close other tabs and try again, or use Chrome or Edge on a computer.";

function show(id) {
  for (const s of ["working", "player"]) $(s).hidden = s !== id;
  $("drop").classList.toggle("compact", !!id);
  $("first").hidden = !!id;
}
function fail(err) { $("error").textContent = err.message; $("error").hidden = false; }
function reset() {
  run++; picks++;
  for (const w of [remover, maker, wordTimer]) w?.end();
  remover = maker = wordTimer = null; timing = 0;      // stops whatever they were doing
  song = null; wanted = null; loaded = null;
  clearTimeout(timer); setLyrics(null); setBig(false);
  player.clear(); dragging = null; stayAwake(false);
  made.clear();
  $("save").textContent = SAVE; $("found").textContent = "";
  show(null); $("error").hidden = $("opening").hidden = true;
  return run;
}

/* ---------- playing ---------- */

let dragging = null;     // where the slider is while it's being moved
$("play").onclick = () => player.playing ? player.pause() : player.play();
$("seek").oninput = () => { dragging = +$("seek").value; };
// Letting go also counts: Safari sends no "change" when the slider ends up back where it started.
function letGo() { if (dragging !== null) { player.seek(dragging); dragging = null; } }
$("seek").onchange = letGo;
for (const end of ["pointerup", "pointercancel", "touchend"]) addEventListener(end, letGo);
const JUMPS = { ArrowLeft: -5, ArrowDown: -5, ArrowRight: 5, ArrowUp: 5, PageDown: -30, PageUp: 30 };
$("seek").onkeydown = e => {
  if (!(e.key in JUMPS) || e.metaKey || e.ctrlKey || e.altKey) return;
  e.preventDefault(); player.seek(player.heard + JUMPS[e.key]);
};
document.addEventListener("keydown", e => {
  if (e.key !== " " || $("player").hidden || (e.target !== $("seek") && e.target.closest("input, select, button, a"))) return;
  e.preventDefault(); if (!e.repeat) $("play").click();
});
// After a mouse click, Space should play or pause, not press the same button again.
$("player").addEventListener("click", e => { if (e.pointerType === "mouse") e.target.closest("button")?.blur(); });
// A phone that locks itself stops the music, so keep the screen on while a song plays.
let awake = null;
function stayAwake(on) {
  awake?.then(lock => lock?.release()).catch(() => {});
  awake = on && navigator.wakeLock ? navigator.wakeLock.request("screen").catch(() => null) : null;
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && player.playing) stayAwake(true); });
function drawPlayer() {
  const at = dragging ?? player.heard, on = player.playing, time = `${clock(Math.floor(at))} / ${clock(Math.floor(player.length))}`;
  if ($("play").classList.contains("on") !== on) { $("play").classList.toggle("on", on); $("play").setAttribute("aria-label", on ? "Pause" : "Play"); stayAwake(on); }
  $("play").disabled = $("seek").disabled = !player.length;
  if ($("time").textContent !== time) { $("time").textContent = time; $("seek").setAttribute("aria-valuetext", time.replace("/", "of")); }
  if (dragging === null) { $("seek").max = player.length || 1; $("seek").value = at; }
}

/* ---------- opening a song ---------- */

$("file").onchange = () => { const [file] = $("file").files; $("file").value = ""; if (file) openSong(file); };
for (const type of ["dragenter", "dragover"]) addEventListener(type, e => { if (e.dataTransfer?.types.includes("Files")) { e.preventDefault(); $("drop").classList.add("over"); } });
for (const type of ["dragleave", "drop"]) addEventListener(type, e => { if (type === "drop" || !e.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", e => { const [file] = e.dataTransfer?.files ?? []; if (file) { e.preventDefault(); openSong(file); } });

const LONGEST = 10 * 60;

/** The file's samples at 44,100 Hz, plus whatever it says about itself. */
async function read(file) {
  const about = { title: "", artist: "", file: songName(file.name), seconds: 0 };
  const tooLong = new Error("That's longer than 10 minutes. Try a shorter file.");
  if (file.size > 400e6) throw new Error("That file is over 400 MB. Try an MP3 or M4A copy.");
  let length = 0;
  try {
    const { parseBlob } = await import("../vendor/tags.mjs"), { common, format } = await parseBlob(file, { skipCovers: true });
    about.title = common.title?.trim().slice(0, 300) || ""; about.artist = common.artist?.trim().slice(0, 300) || ""; length = format.duration || 0;
    // Some MP3s only give a rough length, so count properly before turning one away.
    if (length > LONGEST + 1) length = (await parseBlob(file, { skipCovers: true, duration: true })).format.duration || 0;
  } catch { /* no readable tags: go by the file name */ }
  if (length > LONGEST + 1) throw tooLong;
  let audio;
  try { audio = await new OfflineAudioContext(2, 1, 44100).decodeAudioData(await file.arrayBuffer()); }
  catch { throw new Error("That file couldn't be opened as music. Try an MP3, M4A, WAV or FLAC."); }
  if (audio.duration > LONGEST + 1) throw tooLong;
  if (audio.duration < 5) throw new Error("That's too short to work with. Try a whole song.");
  about.seconds = Math.round(audio.duration);
  if (audio.numberOfChannels > 2) {       // surround: let the browser mix it down to stereo
    const down = new OfflineAudioContext(2, audio.length, 44100), source = down.createBufferSource();
    source.buffer = audio; source.connect(down.destination); source.start();
    audio = await down.startRendering();
  }
  const left = audio.getChannelData(0).slice(), right = audio.getChannelData(audio.numberOfChannels > 1 ? 1 : 0).slice();
  return { about, left, right };
}

async function openSong(file) {
  // A song that's already open stays open until the new file turns out to be usable.
  const pick = ++picks, idle = $("player").hidden && $("working").hidden;
  const start = () => { $("working-title").textContent = file.name; drawSteps({ stage: "reading" }); show("working"); };
  $("error").hidden = true;
  if (idle) start(); else { $("opening").textContent = `Opening ${file.name}…`; $("opening").hidden = false; }
  let opened;
  try { opened = await read(file); }
  catch (err) { if (pick === picks) { $("opening").hidden = true; if (idle) show(null); fail(err); } return; }
  if (pick !== picks) return;
  const mine = reset(), { about, left, right } = opened;
  start();
  try {
    remover = helper("./vocals-worker.js");
    drawSteps({ stage: "model" });
    const parts = await remover.ask("separate", { left, right }, [left.buffer, right.buffer], step => { if (mine === run) drawSteps(step); });
    if (mine !== run) return;
    remover.end(); remover = null;
    drawSteps({ stage: "key" });
    maker = helper("./song-worker.js");
    const { key, voice } = await maker.ask("prepare", parts, Object.values(parts).flat().map(x => x.buffer));
    if (mine !== run) return;
    openPlayer({ id: `${file.name}:${file.size}`, about, voice }, key);
    $("search").value = [about.artist, about.title || about.file].filter(Boolean).join(" ");
    loadLyrics();
  } catch (err) { if (mine === run) { reset(); fail(err); } }
}
$("cancel").onclick = reset;

const STEPS = ["Reading the song", "Getting the vocal remover", "Removing the vocals", "Finding the key"];
function drawSteps(job) {
  const items = [...$("steps").children], at = items.findIndex(li => li.dataset.stage === job.stage);
  $("slow").hidden = !job.slow;
  const said = STEPS[at] ?? ""; if ($("step-now").textContent !== said) $("step-now").textContent = said;   // read out once per step
  STEPS.forEach((text, i) => {
    items[i].className = i < at ? "done" : i === at ? "now" : "";
    items[i].firstElementChild.textContent = text + (i === at && job.progress ? ` ${Math.round(job.progress * 100)}%` : "");
  });
}

/* ---------- lyrics ---------- */

let lines = null, shown = null, nudge = 0;
const REST_AFTER = 10;   // seconds a line stays up before a long gap counts as a break

function setLyrics(found, note = "") {
  lines = found && found.lines; shown = null;
  // When each line comes up: just before its first word, once the last line's words are done.
  let done = 0;
  for (const l of lines || []) {
    l.from = Math.max(done, l.words ? Math.min(l.t, l.words[0][0] - 0.15) : l.t);
    done = l.words ? l.words.at(-1)[0] + 0.25 : l.from;
  }
  $("now").className = "note"; $("now").textContent = note;
  $("before").textContent = $("after").textContent = "";
  if (lines) drawLyrics();
}

let asks = 0;         // bumps on every lyric search
async function loadLyrics(typed = "") {
  const mine = run;
  asks++;
  $("found").textContent = "";
  if (!lines) setLyrics(null, "Finding the words…");
  $("search-go").disabled = true;
  try {
    const got = await findLyrics(song.about, typed);
    if (mine !== run) return;
    useNudge(got);
    setLyrics(got);
    $("found").textContent = `Using: ${got.track} by ${got.artist}.` +
      (got.unsure ? " It's a different length, so the timing may be off." : "");
    timeWords(mine, got);
  } catch (err) {
    if (mine !== run) return;
    $("found").textContent = err.message;
    if (!lines) { setLyrics(null, err.message); showTune(true); }
  } finally { if (mine === run) $("search-go").disabled = false; }
}
// Lines work straight away; single words follow once they've been matched to the singing.
async function timeWords(mine, before) {
  const note = $("found").textContent, mineStill = () => mine === run && lines === before.lines;
  const ask = asks, say = (text = "") => { if (mineStill() && ask === asks) $("found").textContent = note + text; };
  say(" Timing each word…");
  wordTimer ??= helper("./words-worker.js"); timing++;
  let timed;
  try {
    const plain = before.lines.map(({ t, text }) => ({ t, text }));
    timed = await wordTimer.ask("align", { voice: song.voice, lines: plain }, [], ({ stage, progress }) =>
      say(stage === "model" ? ` Getting the word timer ${Math.round(progress * 100)}%` : ` Timing each word ${Math.round(progress * 100)}%`));
  } catch { return say(" Words couldn't be timed one by one, so whole lines are shown."); }
  finally { if (!--timing) { wordTimer.end(); wordTimer = null; } }       // gives its memory back
  if (!mineStill()) return;
  if (!timed.some(Boolean)) return say(" The words don't line up with the singing, so whole lines are shown. If they're wrong, search for others.");
  const got = { ...before, lines: before.lines.map((l, i) => ({ t: l.t, text: l.text, words: timed[i] })) };
  say();
  useNudge(got); setLyrics(got);
}
$("search-form").onsubmit = e => { e.preventDefault(); loadLyrics($("search").value.trim()); };

function drawLyrics() {
  if (!lines) return;
  const t = (dragging ?? player.heard) - nudge;
  let i = -1;
  while (i + 1 < lines.length && lines[i + 1].from <= t) i++;
  const here = lines[i], next = lines.slice(i + 1).find(l => l.text);
  const wait = next ? next.from - t : Infinity;
  const last = here && (here.words ? here.words.at(-1)[0] - REST_AFTER + 3 : here.t);
  const resting = !here || !here.text || (t - last > REST_AFTER && wait > 1);
  // In a break, three dots count down to the next line.
  const state = resting ? "rest" + (next ? Math.min(3, Math.ceil(wait)) : 0) : i;
  if (state === shown) return lightWords(here, t);
  shown = state;
  const now = $("now");
  if (resting) {
    now.className = "rest"; now.textContent = !next ? "" : wait > 3 ? "♪" : "●".repeat(Math.ceil(wait));
    $("before").textContent = "";
  } else {
    now.className = "";
    if (here.words) {
      now.replaceChildren(...here.words.map(w => Object.assign(document.createElement("span"), { textContent: w[1] })));
      lightWords(here, t);
    } else {
      now.textContent = here.text;
      void now.offsetWidth; now.className = "flash";   // restart the flash
    }
    $("before").textContent = i > 0 ? lines[i - 1].text : "";
  }
  $("after").textContent = next ? next.text : "";
}
function lightWords(line, t) {
  if (line?.words && $("now").childElementCount === line.words.length)
    line.words.forEach(([at], i) => $("now").children[i].classList.toggle("on", at <= t));
}
(function tick() { if (!$("player").hidden) { drawPlayer(); drawLyrics(); } requestAnimationFrame(tick); })();

function store(key, value) {
  try { return value === undefined ? localStorage.getItem(key) : localStorage.setItem(key, value); } catch { return null; }
}
function drawNudge() { $("nudge").textContent = (nudge > 0 ? "+" : nudge < 0 ? "−" : "") + Math.abs(nudge).toFixed(1) + " s"; }
// Remembered for these words with this song, so other words start from zero. Whole lines and
// single words are kept apart: word times follow the singing and don't need a fix made for lines.
let nudgeKey = "";
function useNudge(found) {
  const kind = found.lines.some(l => l.words) ? "words2" : "lines";     // raise the number when word timing changes
  nudgeKey = `offset:${song.id}:${found.id}:${kind}`; nudge = +(store(nudgeKey) || 0); drawNudge();
}
function moveWords(by) { nudge = Math.round((nudge + by) * 10) / 10; store(nudgeKey, nudge); shown = null; drawNudge(); }
$("earlier").onclick = () => moveWords(-0.3);
$("later").onclick = () => moveWords(0.3);

function showTune(open) { $("tune").hidden = !open; $("fix").setAttribute("aria-expanded", open); }
$("fix").onclick = () => showTune($("tune").hidden);

// Fill the window ourselves, and the whole screen too where the browser allows it.
function setBig(on) {
  $("player").classList.toggle("big", on);
  document.body.style.overflow = on ? "hidden" : "";
  $("full").textContent = on ? "Exit full screen" : "Full screen";
  if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
}
$("full").onclick = () => {
  const on = !$("player").classList.contains("big");
  setBig(on);
  if (on) document.documentElement.requestFullscreen?.().catch(() => {});
};
document.onfullscreenchange = () => { if (!document.fullscreenElement) setBig(false); };
document.addEventListener("keydown", e => { if (e.key === "Escape") setBig(false); });

/* ---------- key ---------- */

for (const mode of ["major", "minor"])
  for (let i = 0; i < 12; i++) $("original").add(new Option(`${noteName(i)} ${mode}`, `${i} ${mode}`));

const WHITE = [0, 2, 4, 5, 7, 9, 11], BLACK = { 1: 1, 3: 2, 6: 4, 8: 5, 10: 6 };
for (let i = 0; i < 12; i++) {
  const b = document.createElement("button");
  b.type = "button"; b.dataset.note = i;
  b.setAttribute("role", "radio");
  b.setAttribute("aria-label", noteName(i));
  b.append(pretty(NOTES[i]));
  if (FLATS[i]) { const s = document.createElement("small"); s.textContent = pretty(FLATS[i]); b.append(s); }
  if (WHITE.includes(i)) b.className = "white";
  else { b.className = "black"; b.style.left = `${BLACK[i] / 7 * 100}%`; }
  b.onclick = () => setKey(i);
  $("piano").append(b);
}
$("piano").onkeydown = e => {
  const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
  if (!step) return;
  e.preventDefault();
  const next = (+document.activeElement.dataset.note + step + 12) % 12;
  $("piano").children[next].focus();
  setKey(next);
};
$("lower").onclick = () => setKey((song.target + 11) % 12);
$("higher").onclick = () => setKey((song.target + 1) % 12);
function setKey(note) { song.target = note; update(); }

function openPlayer(about, key) {
  song = { ...about, tonic: key.tonic, mode: key.mode, target: key.tonic };
  $("title").textContent = [song.about.artist, song.about.title].filter(Boolean).join(" - ") || song.about.file;
  $("original").value = `${key.tonic} ${key.mode}`;
  $("hint").textContent = key.sure ? "" : `Best guess. It could also be ${noteName(key.alt.tonic)} ${key.alt.mode}.`;
  showTune(false);
  show("player");
  update();
}

$("original").onchange = () => {
  const [tonic, mode] = $("original").value.split(" ");
  // A key the user picked stays picked. If they haven't moved it, the sound stays as it is.
  const untouched = song.target === song.tonic;
  song.tonic = +tonic; song.mode = mode;
  if (untouched) song.target = song.tonic;
  $("hint").textContent = untouched ? "Name changed. The sound stays the same until you pick a key." : "Set by you. Moving the music to match.";
  update();
};

// Nearest direction: from 6 semitones lower to 5 higher.
const shiftOf = s => ((s.target - s.tonic + 18) % 12) - 6;
const busy = () => $("player").classList.contains("busy");

let timer;
function update() {
  const semis = shiftOf(song);
  for (const b of $("piano").children) {
    const on = +b.dataset.note === song.target;
    b.setAttribute("aria-checked", on); b.tabIndex = on ? 0 : -1;
  }
  $("lower").disabled = semis === -6; $("higher").disabled = semis === 5;
  if (wanted !== semis) {
    wanted = semis;
    $("player").classList.add("busy");
    $("save").disabled = true;
    clearTimeout(timer);
    timer = setTimeout(() => loadAudio(semis), made.has(semis) ? 0 : 250);  // skip keys passed over quickly
  }
  describe();
}

async function loadAudio(semis) {
  const mine = run, stillMine = () => mine === run && wanted === semis;
  const broken = message => {
    if (!stillMine()) return;
    $("player").classList.remove("busy");
    wanted = null;
    if (loaded !== null) {   // show the key that can still be heard
      song.target = (song.tonic + loaded + 12) % 12;
      wanted = loaded;
      $("save").disabled = false;
      update();
    }
    $("shift").textContent = message;
  };
  // The new version is made while the old one keeps playing.
  if (!made.has(semis)) {
    let sound;
    try { sound = await maker.ask("version", { semis }); } catch (err) { return broken(err.message); }
    if (mine !== run || !sound) return;
    const keep = player.length > 300 ? 2 : 4;    // each version of a 10-minute song takes 100 MB
    for (const old of [...made.keys()].filter(k => k !== loaded).slice(0, Math.max(0, made.size + 1 - keep))) made.delete(old);
    made.set(semis, sound);
  }
  if (!stillMine()) return;

  let ready;
  try { ready = player.make(made.get(semis)); }
  catch { made.delete(semis); return broken("Couldn't play that version. Close other tabs and pick the key again."); }
  // In Firefox the sound clock stands still while code runs, so let it catch up before using it.
  await new Promise(r => setTimeout(r));
  if (!stillMine()) return;
  player.use(ready);                            // carries on from the same spot
  loaded = semis;
  $("player").classList.remove("busy");
  $("save").disabled = false;
  describe();
}

$("save").onclick = async () => {
  const mine = run, semis = loaded, b = $("save");
  const name = `${$("title").textContent} (${NOTES[(song.tonic + semis + 12) % 12]} ${song.mode}).mp3`.replace(/[\\/:*?"<>|]+/g, "_");
  b.disabled = true; b.textContent = "Making MP3…";
  try {
    const url = URL.createObjectURL(await maker.ask("mp3", { semis }));
    if (mine === run) Object.assign(document.createElement("a"), { href: url, download: name }).click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  } catch (err) { if (mine === run) $("shift").textContent = err.message; }
  if (mine === run) { b.textContent = SAVE; b.disabled = busy(); }
};

function describe() {
  const semis = shiftOf(song), n = Math.abs(semis);
  $("key-name").textContent = `${noteName(song.target)} ${song.mode}`;
  $("shift").textContent = busy() ? "Changing key…" : !semis ? "Original key"
    : `${n} semitone${n > 1 ? "s" : ""} ${semis > 0 ? "higher" : "lower"}` + (n > 4 ? ", may sound unnatural" : "");
}
