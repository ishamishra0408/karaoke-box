// Timed lyrics from lrclib.net, a free community database.
//
// The visitor's browser sends it the song's title and artist (from the file's tags or
// name) or what they type. Lyrics come back with a time per line.
const URL_ = "https://lrclib.net/api/search";
const BRACKETS = /[([【].*?[)\]】]/g;
const NOISE = /[([【][^)\]】]*(?<![\p{L}\p{N}])(official|video|audio|lyrics?|visuali[sz]er|hd|hq|4k|mv|m\/v|remaster(ed)?|creative commons|no ?copyright|karaoke|explicit|clean|music)(?![\p{L}\p{N}])[^)\]】]*[)\]】]/giu;
// The same kind of wording outside brackets, only dropped from searches.
const LABEL = /(?<![\p{L}\p{N}])(full (video|audio)( song)?|full song|(official )?(music|lyric(al|s)?) video|official (video|audio|mv|m\/v)|with lyrics|lyrical|lyrics|video song|title (track|song)|m\/?v|hd|4k|\d{2,3} ?kbps)(?![\p{L}\p{N}])/giu;
const SPLIT = /\s*(?:[|｜•]|\/\/| [-–—] )\s*/;
const GUEST = /\s*[([]?(?<![\p{L}\p{N}])(?:feat|ft|featuring)(?![\p{L}\p{N}])\.?.*/iu;
const SMALL = new Set(["the", "a", "an", "and", "of", "with", "feat", "ft", "official", "music", "records", "band"]);
const NOT_SUNG = new Set(["instrumental", "karaoke", "tribute", "cover"]);

/** "03 - Some_Song.mp3" -> "Some Song". Names like "7 Years" keep their number. */
export const songName = file => file.slice(0, 300).replace(/\.\w{2,5}$/, "").replace(/_/g, " ").replace(/^(?:0\d{1,2}|\d{1,3}(?=\s*[.-]))[\s.-]+(?=\D)/, "").trim();

/** LRC text -> [{ t: seconds, text }], in time order. Empty text means a break. */
export function parse(text) {
  const early = +(text.match(/\[offset:\s*([+-]?\d{1,6})\s*\]/i)?.[1] ?? 0) / 1000, out = new Map();
  for (const row of text.split(/\r?\n/).slice(0, 2000)) {
    const stamp = /\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]/g;
    const words = row.replace(stamp, "").replace(/<\d+:\d+(?:\.\d+)?>/g, "").trim().slice(0, 300);
    for (const [, m, s] of row.matchAll(stamp)) {
      const t = Math.round(Math.max(0, m * 60 + +s.replace(":", ".") - early) * 100) / 100, had = out.get(t);
      // Two lines at one time are usually the words and their translation.
      out.set(t, had && words ? `${had}\n${words}` : had || words);
    }
  }
  return [...out].sort((a, b) => a[0] - b[0]).map(([t, text]) => ({ t, text }));
}

// Accents are ignored, in any script.
const plain = text => text.replace(/['’]/g, "").normalize("NFKD").replace(/[̀-ͯ]/g, "").toLowerCase();
const wordsOf = text => new Set(plain(text).match(/[\p{L}\p{N}\p{M}]+/gu) ?? []);
const without = (words, drop) => new Set([...words].filter(w => !drop.has(w)));

/** How much of `words` appears in `text`. Scripts without spaces are looked up inside it. */
function known(text) {
  const words = wordsOf(text), run = [...plain(text).matchAll(/[\p{L}\p{N}\p{M}]+/gu)].join("");
  const share = some => [...some].filter(w => words.has(w) || (/[^\x00-\x7f]/.test(w) && run.includes(w))).length / Math.max(1, some.size);
  return { words, share };
}

function sameTitle(name, about) {
  name = name.replace(NOISE, " ");
  return [name, name.replace(BRACKETS, " ")].some(v => wordsOf(v).size && about.share(wordsOf(v)) >= 0.75);   // with and without "(...)"
}

/** Any one of the credited artists, in full, ignoring words like "the". */
function sameArtist(artist, about) {
  if (!wordsOf(artist).size) return true;
  return artist.split(/[,&;/+]| and | x | feat\.? | ft\.? /i).some(who => {
    const main = without(wordsOf(who), SMALL), words = main.size ? main : wordsOf(who);
    return words.size && about.share(words) === 1;
  });
}

/** Searches to try, from exact to loose. Long titles find nothing if sent whole. */
export function queries(title, artist) {
  const tidy = x => x.replace(/["“”'‘’「」]|\s+/g, " ").replace(/\s+/g, " ").trim();
  const parts = title.replace(NOISE, " ").split(SPLIT).map(x => tidy(x.replace(BRACKETS, " ").replace(LABEL, " ").replace(GUEST, ""))).filter(Boolean);
  const out = parts.length > 1 ? [parts.slice(0, 2).join(" ")] : [];
  if (parts.length) out.push(`${artist} ${parts[0]}`, parts[0]);
  if (parts.length > 1) out.push(parts[1]);
  return [...new Set(out.map(tidy))].filter(Boolean);
}

/**
 * The best result with timed lyrics that really is this song, or null.
 *
 * `about` is everything known about the song; `title` is the part that names it.
 * For a typed search both are what the user typed, and most of it must appear.
 */
export function pick(results, seconds, about, title, typed = false) {
  const song = known(about), asked = without(wordsOf(title), SMALL);
  let best = null;
  for (const r of results) {
    const name = (r.trackName || "").slice(0, 300), artist = (r.artistName || "").slice(0, 300), lines = parse(r.syncedLyrics || "");
    if (lines.filter(l => l.text).length < 3) continue;
    const missing = 1 - known(`${name} ${artist} ${(r.albumName || "").slice(0, 300)}`).share(asked);
    if (typed ? missing > 0.34 : !(sameTitle(name, song) && sameArtist(artist, song))) continue;
    const gap = Math.abs((r.duration || 0) - seconds), odd = [...wordsOf(`${name} ${artist}`)].some(w => NOT_SUNG.has(w) && !song.words.has(w));
    const rank = [+odd, Math.round(missing * 100), +(gap > 2), Math.round(gap), -lines.length];
    const at = best ? rank.findIndex((v, i) => v !== best.rank[i]) : 0;
    if (!best || (at >= 0 && rank[at] < best.rank[at])) best = { rank, id: r.id, track: name, artist, gap, lines };
  }
  return best;
}

async function search(params) {
  let found;
  try {
    const res = await fetch(`${URL_}?${new URLSearchParams(params)}`, { signal: AbortSignal.timeout(15000), referrerPolicy: "no-referrer" });
    if (!res.ok) throw 0;
    found = await res.json();
  } catch { throw new Error("Couldn't reach the lyrics service. Check your connection and try again."); }
  return Array.isArray(found) ? found : [];
}

/** Finds lyrics for a song { title, artist, file, seconds }, or for what the user typed. */
export async function findLyrics({ title, artist, file, seconds }, typed = "", ask = search) {
  let hit = null;
  if (typed) hit = pick(await ask({ q: typed }), seconds, typed, typed, true);
  else {
    const name = title || file, about = `${file} ${title} ${artist}`;
    const tries = title && artist ? [{ track_name: title, artist_name: artist }] : [];
    for (const params of [...tries, ...queries(name, artist).map(q => ({ q }))]) {
      const got = pick(await ask(params), seconds, about, name.replace(NOISE, " "));
      if (got && (!hit || got.gap < hit.gap)) hit = got;
      if (hit && hit.gap <= 3) break;
    }
  }
  if (!hit) throw new Error("No timed lyrics found for this song.");
  return { id: hit.id, track: hit.track, artist: hit.artist, lines: hit.lines, unsure: hit.gap > 3 };
}
