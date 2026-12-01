// Live mode for Google Meet, in the browser (Chrome or Edge on macOS, Windows, Ubuntu). Two directions:
//   A · speak: your mic -> phrases -> /api/live -> played into a virtual microphone that Meet uses as its mic
//   B · hear:  the Meet tab's sound (tab sharing) -> phrases -> /api/live?mode=listen -> your headphones
// Phrases are cut at pauses by the same detector as spasht/live.py.
"use strict";

(() => {
  const API = String(window.SPASHT_API_URL || "").replace(/\/+$/, "");
  const $ = (id) => document.getElementById(id);
  // BlackHole (macOS), VB-Cable (Windows), our PulseAudio/PipeWire devices (Ubuntu), and other common ones
  const VIRTUAL = /blackhole|vb-?cable|cable (input|output)|virtual|loopback|soundflower|spasht|null sink|monitor of/i;
  const CAN_ROUTE = "setSinkId" in HTMLMediaElement.prototype;
  const CAN_SHARE_TAB = !!navigator.mediaDevices?.getDisplayMedia;

  // ---------- phrase detector (a port of Segmenter in spasht/live.py) ----------
  // The longer a phrase gets, the shorter the pause that ends it. Someone who doesn't pause is cut at the quietest
  // moment in the last 1.5 s before maxPhrase, and the rest starts the next phrase, so nothing is lost.
  class Segmenter {
    constructor(sr, { endSilence = 0.5, minSpeech = 0.3, maxPhrase = 4, preRoll = 0.3, minLevel = 0.006, calibrate = true } = {}) {
      this.frame = Math.round(sr * 0.03);
      const fps = this.fps = sr / this.frame;
      const maxFrames = Math.floor(maxPhrase * fps);
      Object.assign(this, { endFrames: Math.floor(endSilence * fps), minFrames: Math.floor(minSpeech * fps), maxFrames,
        lookBack: Math.min(Math.floor(1.5 * fps), maxFrames >> 1), pre: Math.floor(preRoll * fps), minLevel, noise: minLevel,
        calibrate: calibrate ? Math.floor(0.45 * fps) : 0, buf: [], levels: [], ring: [], speech: 0, quiet: 0,
        active: false, continued: false, endedAgo: 0 });  // endedAgo: seconds since the last finished phrase's final speech
    }
    isSpeech(rms) { return rms > Math.max(this.minLevel, this.noise * 3); }
    feed(frame) {  // returns a finished phrase (array of frames) or null
      let sum = 0;
      for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
      const rms = Math.sqrt(sum / frame.length + 1e-12);
      if (this.calibrate > 0) {
        this.calibrate--;
        const level = this.noise > this.minLevel ? Math.max(this.noise, rms) : Math.max(rms, this.minLevel / 3);
        this.noise = Math.min(level, 0.02);  // if someone is already talking, don't mistake them for noise
        return null;
      }
      const speech = this.isSpeech(rms);
      if (!speech) this.noise = 0.95 * this.noise + 0.05 * Math.max(rms, this.minLevel / 3);
      if (!this.active) {
        this.ring.push(frame);
        if (this.ring.length > this.pre) this.ring.shift();
        if (speech) {
          Object.assign(this, { active: true, buf: [...this.ring], speech: 1, quiet: 0,
            levels: [...new Array(Math.max(0, this.ring.length - 1)).fill(0), rms] });
        }
        return null;
      }
      this.buf.push(frame);
      this.levels.push(rms);
      if (speech) { this.speech++; this.quiet = 0; } else this.quiet++;
      if (this.quiet >= this.pauseNeeded()) return this.finish();
      return this.buf.length >= this.maxFrames ? this.cut() : null;
    }
    pauseNeeded() {
      const seconds = this.buf.length / this.fps;
      return Math.max(4, Math.floor(this.endFrames / (seconds < 3 ? 1 : seconds < 4.5 ? 2 : 3)));
    }
    cut() {
      const from = this.buf.length - this.lookBack, L = this.levels;
      let at = from + 1, lowest = Infinity;
      for (let i = from + 1; i < L.length - 1; i++) {  // average of 3 frames; the latest one wins a tie
        const level = (L[i - 1] + L[i] + L[i + 1]) / 3;
        if (level <= lowest) { lowest = level; at = i; }
      }
      const rest = this.buf.slice(at), levels = L.slice(at), quiet = this.quiet;
      this.buf = this.buf.slice(0, at);
      this.quiet = 0;
      const phrase = this.finish();
      Object.assign(this, { endedAgo: rest.length / this.fps, active: true, continued: true, buf: rest, levels,
        speech: levels.filter((l) => this.isSpeech(l)).length, quiet: Math.min(quiet, rest.length) });
      return phrase;
    }
    finish() {
      const { buf, speech, quiet, continued } = this;
      Object.assign(this, { active: false, continued: false, buf: [], levels: [], ring: [], speech: 0, quiet: 0,
        endedAgo: quiet / this.fps });
      if (speech < (continued ? 2 : this.minFrames)) return null;  // a cough or a click, unless it ends a cut phrase
      return buf.slice(0, buf.length - Math.max(0, quiet - Math.floor(0.15 * this.fps)));  // keep a short tail
    }
  }

  // How long a "data:audio/wav;base64,..." clip lasts, from its header
  function wavSeconds(dataUrl) {
    try {
      const b64 = dataUrl.slice(dataUrl.indexOf(",") + 1);
      const head = Uint8Array.from(atob(b64.slice(0, 60)), (c) => c.charCodeAt(0));
      const bytesPerSecond = new DataView(head.buffer).getUint32(28, true);
      return bytesPerSecond ? Math.max(0, b64.length * 0.75 - 44) / bytesPerSecond : 0;
    } catch (_) {
      return 0;
    }
  }

  // Float32 PCM at any rate -> 16 kHz mono 16-bit WAV
  async function toWav16k(pcm, rate) {
    const ctx = new OfflineAudioContext(1, Math.ceil(pcm.length / rate * 16000), 16000);
    const buf = ctx.createBuffer(1, pcm.length, rate);
    buf.copyToChannel(pcm, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start();
    const y = (await ctx.startRendering()).getChannelData(0);
    const out = new DataView(new ArrayBuffer(44 + y.length * 2));
    const text = (o, s) => [...s].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
    text(0, "RIFF"); out.setUint32(4, 36 + y.length * 2, true); text(8, "WAVE"); text(12, "fmt ");
    out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true); out.setUint32(24, 16000, true);
    out.setUint32(28, 32000, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true); text(36, "data");
    out.setUint32(40, y.length * 2, true);
    for (let i = 0; i < y.length; i++) out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, y[i])) * 0x7fff, true);
    return new Blob([out], { type: "audio/wav" });
  }

  // Chrome won't start a page's first sound while its tab is in the background, and by the time the first phrase
  // is ready, people are looking at their meeting. So each Start button first plays a moment of silence, while this
  // page is still in front. After that, Chrome lets the page play in the background.
  async function unlockSound() {
    const rate = 8000, n = rate * 0.3, v = new DataView(new ArrayBuffer(44 + n * 2));  // 0.3 s of silent 16-bit WAV
    const text = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
    text(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); text(8, "WAVEfmt "); v.setUint32(16, 16, true);
    v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true); text(36, "data"); v.setUint32(40, n * 2, true);
    const url = URL.createObjectURL(new Blob([v], { type: "audio/wav" }));
    const el = new Audio(url);
    await new Promise((resolve) => {  // never hold up the Start button for long
      const timer = setTimeout(resolve, 1500);
      el.onended = el.onerror = () => { clearTimeout(timer); resolve(); };
      el.play().catch(resolve);
    });
    URL.revokeObjectURL(url);
  }

  // ---------- one live run: an audio stream in, converted phrases out ----------
  class Runner {
    constructor({ mode, statusId, logId, accent, ownVoice = () => false, sink = "", calibrate = true, onEnd = () => {} }) {
      Object.assign(this, { mode, statusId, logId, accent, ownVoice, sink, calibrate, onEnd,
        running: false, queue: [], busy: false, ready: [], speaking: false, el: null, skipped: 0, history: [],
        session: crypto.randomUUID() });
    }
    say(text, bad = false) {
      $(this.statusId).textContent = text;
      $(this.statusId).className = "status" + (bad ? " bad" : "");
    }
    async start(stream) {
      this.stream = stream;
      this.ctx = new AudioContext();
      await this.ctx.resume();
      const tap = "class Tap extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('spasht-tap',Tap)";
      await this.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([tap], { type: "text/javascript" })));
      const node = new AudioWorkletNode(this.ctx, "spasht-tap");
      const seg = new Segmenter(this.ctx.sampleRate, { calibrate: this.calibrate });
      let pending = new Float32Array(0);
      node.port.onmessage = ({ data }) => {
        if (!this.running) return;
        const joined = new Float32Array(pending.length + data.length);
        joined.set(pending); joined.set(data, pending.length);
        let i = 0;
        for (; i + seg.frame <= joined.length; i += seg.frame) {
          const phrase = seg.feed(joined.slice(i, i + seg.frame));
          if (phrase) this.enqueue(phrase, this.ctx.sampleRate, seg.endedAgo);
        }
        pending = joined.slice(i);
      };
      this.ctx.createMediaStreamSource(stream).connect(node);
      stream.getTracks().forEach((t) => t.addEventListener("ended", () => this.running && this.stop("The shared tab or microphone stopped.")));
      this.running = true;
      $(this.logId).replaceChildren();
    }
    stop(why = "Stopped.") {
      this.running = false;
      this.queue = [];
      this.ready = [];
      this.el?.pause();  // be quiet at once
      this.stream?.getTracks().forEach((t) => t.stop());
      this.ctx?.close();
      this.stream = this.ctx = null;
      this.say(why);
      this.onEnd();
    }
    enqueue(frames, rate, endedAgo = 0) {
      const pcm = new Float32Array(frames.reduce((n, f) => n + f.length, 0));
      let o = 0;
      for (const f of frames) { pcm.set(f, o); o += f.length; }
      this.queue.push({ pcm, rate, ended: performance.now() - endedAgo * 1000 });
      if (this.queue.length > 4) { this.queue.shift(); this.skipped++; }  // drop the oldest rather than lag further
      if (!this.busy) this.work();
    }
    // Converting and playing run side by side: the next phrase is converted while this one plays.
    async work() {
      this.busy = true;
      while (this.running && this.queue.length) {
        const item = this.queue.shift();
        this.say(`Converting a phrase${this.queue.length ? ` (${this.queue.length} more waiting)` : ""}…${this.warning()}`);
        try {
          const form = new FormData();
          form.append("audio", await toWav16k(item.pcm, item.rate), "phrase.wav");
          form.append("accent", this.accent());
          form.append("session", this.session);
          form.append("own_voice", this.ownVoice() ? "1" : "0");
          form.append("mode", this.mode);
          const r = await fetch(API + "/api/live", { method: "POST", body: form, signal: AbortSignal.timeout(20000) });
          const body = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(body.detail || `The server said no (${r.status}).`);
          if (body.audio && this.running) {
            this.ready.push({ audio: body.audio, text: body.text, ended: item.ended, seconds: wavSeconds(body.audio),
              arrived: performance.now() });
            this.speak();
          }
          if (this.running) this.say(`Listening…${body.voice ? ` ${body.voice}.` : ""}${this.warning()}`);
        } catch (e) {
          const why = e.name === "TimeoutError" ? "The Spasht server took too long."
            : e.message === "Failed to fetch" ? "Can't reach the Spasht server. Make sure it's running." : e.message;
          if (this.running) this.say(why + " Still listening.", true);
        }
      }
      this.busy = false;
    }
    warning() {
      return this.skipped ? ` ⚠️ ${this.skipped} phrase${this.skipped > 1 ? "s" : ""} skipped to keep up.` : "";
    }
    async speak() {
      if (this.speaking) return;
      this.speaking = true;
      while (this.running && this.ready.length) {
        const item = this.ready.shift();
        // Talk a little faster to catch up: count how long this phrase has waited, and what's queued behind it.
        const waiting = (performance.now() - item.arrived) / 1000 + this.ready.reduce((n, r) => n + r.seconds, 0);
        try {
          await this.play(item.audio, waiting > 1.5 ? 1.25 : waiting > 0.5 ? 1.12 : 1,
            () => this.log(item.text, (performance.now() - item.ended) / 1000));
        } catch (e) {
          if (this.running) {
            this.say((e.message === "held back" ? "Your browser is holding back the sound. Open this Spasht tab for a moment."
              : "The sound couldn't be played. Check the chosen output device.") + " Still listening.", true);
          }
        }
      }
      this.speaking = false;
    }
    async play(src, speed = 1, onStart = () => {}) {
      const el = this.el = new Audio();
      if (this.sink && CAN_ROUTE) await el.setSinkId(this.sink);
      if (!this.running) return;
      el.preservesPitch = true;
      el.src = src;
      el.playbackRate = speed;
      let timer;
      try {
        await new Promise((resolve, reject) => {
          timer = setTimeout(() => reject(new Error("held back")), 5000);  // never let one stuck sound block the rest
          el.onended = el.onpause = resolve;  // paused by Stop
          el.onerror = () => reject(new Error("playback failed"));
          el.onplaying = () => { clearTimeout(timer); el.onplaying = null; onStart(); };
          el.play().catch((e) => (this.running ? reject(e) : resolve()));
        });
      } finally {
        clearTimeout(timer);
        el.onplaying = null;
        el.pause();  // a sound that was held back must not start later, over a newer phrase
      }
    }
    log(text, delay) {
      this.history = [{ text, delay }, ...this.history].slice(0, 5);
      $(this.logId).replaceChildren(...this.history.map((h) => {
        const li = document.createElement("li");
        li.append(Object.assign(document.createElement("span"), { textContent: h.text }),
                  Object.assign(document.createElement("span"), { textContent: `${h.delay.toFixed(1)} s behind` }));
        return li;
      }));
    }
  }

  // ---------- shared bits ----------
  function accentChips(containerId, name) {
    const quick = (window.SPASHT_ACCENTS && window.SPASHT_ACCENTS.quick) || [];
    $(containerId).replaceChildren(...quick.map((a) => {
      const label = document.createElement("label");
      label.className = "chip";
      const radio = Object.assign(document.createElement("input"), { type: "radio", name, value: a.id, checked: a.id === "uk" });
      label.append(radio, Object.assign(document.createElement("span"), { textContent: a.name }));
      return label;
    }));
    return () => document.querySelector(`input[name="${name}"]:checked`)?.value;
  }

  function detectOS() {
    const p = (navigator.userAgentData?.platform || navigator.platform || navigator.userAgent).toLowerCase();
    return p.includes("mac") ? "mac" : p.includes("win") ? "windows" : p.includes("linux") || p.includes("x11") ? "linux" : "";
  }

  function showSetupFor(os) {
    const names = { mac: "macOS", windows: "Windows", linux: "Ubuntu / Linux" };
    $("os-name").textContent = names[os] || "your computer";
    document.querySelectorAll("#setup .os").forEach((el) => (el.hidden = !!os && el.dataset.os !== os));
    $("os-all").hidden = !os;
  }

  // ---------- A · speak ----------
  const speakAccent = accentChips("live-accents", "live-accent");
  let speaker = null;

  async function findDevices() {
    try {  // device names are only shown once the browser may use the microphone
      const s = await navigator.mediaDevices.getUserMedia({ audio: true });
      s.getTracks().forEach((t) => t.stop());
    } catch (_) {
      return sayA("Allow microphone access in the browser so Spasht can list your devices.", true);
    }
    const all = await navigator.mediaDevices.enumerateDevices();
    const fill = (select, kind, prefer) => {
      const list = all.filter((d) => d.kind === kind && d.deviceId !== "communications");
      const keep = select.value;
      select.replaceChildren(...list.map((d) => new Option(d.label || "Unnamed device", d.deviceId)));
      const pick = list.find((d) => d.deviceId === keep) || list.find(prefer);
      if (pick) select.value = pick.deviceId;
      return list;
    };
    fill($("live-in"), "audioinput", (d) => !VIRTUAL.test(d.label));
    const outs = fill($("live-out"), "audiooutput", (d) => VIRTUAL.test(d.label) && !/monitor of/i.test(d.label));
    const found = outs.some((d) => VIRTUAL.test(d.label));
    sayA(found ? "Found your virtual microphone. Pick an accent and press Start speaking live."
               : "⚠️ No virtual microphone found yet. Follow the setup steps above, then press Find devices again.", !found);
  }

  function sayA(text, bad = false) {
    $("live-status").textContent = text;
    $("live-status").className = "status" + (bad ? " bad" : "");
  }

  function lockA(on) {
    $("live-start").disabled = on;
    $("live-stop").disabled = !on;
    for (const id of ["live-in", "live-out", "live-own", "live-find"]) $(id).disabled = on;
    document.querySelectorAll('input[name="live-accent"]').forEach((r) => (r.disabled = on));
  }

  async function startSpeaking() {
    if (!API) return sayA("This page isn't connected to a Spasht server yet.", true);
    const out = $("live-out").value;
    if (!out) return sayA("Press Find devices and choose your virtual microphone first.", true);
    if (!VIRTUAL.test($("live-out").selectedOptions[0]?.text || "") &&
        !confirm("The output you picked doesn't look like a virtual microphone, so Meet won't hear it. Start anyway?")) return;
    await unlockSound();
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: {
        deviceId: $("live-in").value ? { exact: $("live-in").value } : undefined,
        echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    } catch (_) {
      return sayA("Spasht can't use that microphone. Allow microphone access, or pick another one.", true);
    }
    speaker = new Runner({ mode: "speak", statusId: "live-status", logId: "live-log", accent: speakAccent,
                           ownVoice: () => $("live-own").checked, sink: out, onEnd: () => lockA(false) });
    await speaker.start(stream);
    lockA(true);
    speaker.say("Listening… say something. (The first phrase takes longer while the server warms up.)");
  }

  // ---------- B · hear ----------
  const hearAccent = accentChips("hear-accents", "hear-accent");
  let hearer = null;

  function lockB(on) {
    $("hear-start").disabled = on;
    $("hear-stop").disabled = !on;
    $("hear-mute").disabled = on;
    document.querySelectorAll('input[name="hear-accent"]').forEach((r) => (r.disabled = on));
  }

  async function startHearing() {
    const say = (t, bad) => { $("hear-status").textContent = t; $("hear-status").className = "status" + (bad ? " bad" : ""); };
    if (!API) return say("This page isn't connected to a Spasht server yet.", true);
    await unlockSound();  // well within the few seconds the browser gives a click to open the sharing window
    let stream;
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        video: true,  // browsers only share tab audio together with the picture; the picture is dropped at once
        audio: { suppressLocalAudioPlayback: $("hear-mute").checked, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        preferCurrentTab: false, selfBrowserSurface: "exclude", surfaceSwitching: "include", systemAudio: "exclude" });
    } catch (_) {
      return say("Sharing was cancelled. Press Start hearing live and choose your Google Meet tab.", true);
    }
    stream.getVideoTracks().forEach((t) => t.stop());
    if (!stream.getAudioTracks().length) {
      stream.getTracks().forEach((t) => t.stop());
      return say("No sound came with that share. Choose the Google Meet tab and turn on \"Also share tab audio\".", true);
    }
    hearer = new Runner({ mode: "listen", statusId: "hear-status", logId: "hear-log", accent: hearAccent,
                          calibrate: false, onEnd: () => lockB(false) });  // tab sound has no room noise to learn
    await hearer.start(new MediaStream(stream.getAudioTracks()));
    lockB(true);
    hearer.say("Listening to the meeting… what others say will play here in your headphones.");
  }

  // ---------- wire up ----------
  showSetupFor(detectOS());
  $("os-all").addEventListener("click", () => showSetupFor(""));
  if (!CAN_ROUTE) for (const id of ["live-in", "live-out", "live-find", "live-start", "live-own"]) $(id).disabled = true;
  if (!CAN_SHARE_TAB) for (const id of ["hear-start", "hear-mute"]) $(id).disabled = true;
  $("live-unsupported").hidden = CAN_ROUTE && CAN_SHARE_TAB;
  $("live-find").addEventListener("click", findDevices);
  $("live-start").addEventListener("click", startSpeaking);
  $("live-stop").addEventListener("click", () => speaker?.stop());
  $("hear-start").addEventListener("click", startHearing);
  $("hear-stop").addEventListener("click", () => hearer?.stop());
  navigator.mediaDevices?.addEventListener?.("devicechange", () => { if (!speaker?.running && $("live-out").options.length) findDevices(); });
  window.SpashtLive = { Segmenter, toWav16k, wavSeconds, unlockSound, Runner, detectOS, showSetupFor };  // for testing in the browser console
})();
