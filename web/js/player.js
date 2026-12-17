// Plays the song, and knows exactly which moment is being heard.
//
// A browser's own player can report a place it isn't playing (seconds off in Safari), which
// puts the words out of time. So each version is started at an exact moment on the sound
// hardware's clock, and the words follow that same clock.
const FADE = 0.03;

export function makePlayer(rate) {
  let ctx = null, sound = null, now = null;      // now: { source, level, began } while playing
  let from = 0;                                  // place in the song at clock time now.began
  const length = () => sound ? sound.duration : 0;
  const place = () => Math.min(length(), now ? from + Math.max(0, ctx.currentTime - now.began) : from);

  function context() {
    if (ctx) return ctx;
    if (navigator.audioSession) navigator.audioSession.type = "playback";    // iPhone: play even on silent
    ctx = new AudioContext({ sampleRate: rate });
    // A phone call or a locked screen stops the clock, so show that it has stopped.
    ctx.onstatechange = () => { if (now && ctx.state !== "running") pause(); };
    return ctx;
  }
  function stop(at) {
    const { source, level } = now; now = null;
    source.onended = null;
    level.gain.setValueAtTime(1, at); level.gain.linearRampToValueAtTime(0, at + FADE);
    source.stop(at + FADE);
  }
  function start(at, spot) {
    const source = ctx.createBufferSource(), level = ctx.createGain();
    source.buffer = sound; source.connect(level).connect(ctx.destination);
    level.gain.setValueAtTime(0, at); level.gain.linearRampToValueAtTime(1, at + FADE);
    source.onended = () => { if (now?.source === source) { now = null; from = length(); } };
    source.start(at, spot);
    from = spot; now = { source, level, began: at };
  }
  // Swap what is playing at one moment, so nothing is skipped or repeated.
  function restart(spot) {
    const at = ctx.currentTime + 0.02;
    if (now) { spot ??= from + at - now.began; stop(at); }
    if (spot < length()) start(at, Math.max(0, spot)); else from = length();
  }
  function pause() { if (!now) return; from = place(); stop(ctx.currentTime); }

  return {
    get playing() { return !!now; },
    get length() { return length(); },
    /** The place being heard, allowing for the time sound takes to reach the speakers. */
    get heard() { return now ? Math.max(0, place() - (ctx.outputLatency || ctx.baseLatency || 0)) : from; },
    /** 16-bit samples -> a version that can be played. */
    make(channels) {
      const next = context().createBuffer(channels.length, channels[0].length, rate);
      channels.forEach((from16, c) => { const to = next.getChannelData(c); for (let i = 0; i < to.length; i++) to[i] = from16[i] / 32767; });
      return next;
    },
    /** Use this version from now on, at the same place. */
    use(next) { sound = next; if (now) restart(); else from = Math.min(from, length()); },
    async play() {
      if (now || !sound) return;
      await ctx.resume();                        // browsers only allow sound after a click
      if (!now && sound) restart(from >= length() - 0.05 ? 0 : from);
    },
    pause,
    seek(spot) { if (now) restart(spot); else from = Math.min(length(), Math.max(0, spot)); },
    clear() { if (now) stop(ctx.currentTime); sound = null; from = 0; },
  };
}
