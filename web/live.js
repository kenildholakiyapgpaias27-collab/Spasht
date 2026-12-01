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
  class Segmenter {
    constructor(sr, { endSilence = 0.6, minSpeech = 0.45, maxPhrase = 12, preRoll = 0.3, minLevel = 0.006, calibrate = true } = {}) {
      this.frame = Math.round(sr * 0.03);
      const fps = sr / this.frame;
      Object.assign(this, { endFrames: Math.round(endSilence * fps), minFrames: Math.round(minSpeech * fps),
        maxFrames: Math.round(maxPhrase * fps), pre: Math.round(preRoll * fps), minLevel, noise: minLevel,
        calibrate: calibrate ? Math.round(0.45 * fps) : 0, buf: [], ring: [], speech: 0, quiet: 0, active: false });
    }
    feed(frame) {  // returns a finished phrase (array of frames) or null
      let sum = 0;
      for (let i = 0; i < frame.length; i++) sum += frame[i] * frame[i];
      const rms = Math.sqrt(sum / frame.length + 1e-12);
      if (this.calibrate > 0) {
        this.calibrate--;
        this.noise = this.noise > this.minLevel ? Math.max(this.noise, rms) : Math.max(rms, this.minLevel / 3);
        return null;
      }
      const speech = rms > Math.max(this.minLevel, this.noise * 3);
      if (!speech) this.noise = 0.95 * this.noise + 0.05 * Math.max(rms, this.minLevel / 3);
      if (!this.active) {
        this.ring.push(frame);
        if (this.ring.length > this.pre) this.ring.shift();
        if (speech) Object.assign(this, { active: true, buf: [...this.ring], speech: 1, quiet: 0 });
        return null;
      }
      this.buf.push(frame);
      if (speech) { this.speech++; this.quiet = 0; } else this.quiet++;
      return this.quiet >= this.endFrames || this.buf.length >= this.maxFrames ? this.finish() : null;
    }
    finish() {
      const { buf, speech, quiet } = this;
      Object.assign(this, { active: false, buf: [], ring: [], speech: 0, quiet: 0 });
      if (speech < this.minFrames) return null;  // a cough or a click, not speech
      return buf.slice(0, buf.length - Math.max(0, quiet - Math.round(this.endFrames / 4)));  // keep a short tail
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

  // ---------- one live run: an audio stream in, converted phrases out ----------
  class Runner {
    constructor({ mode, statusId, logId, accent, ownVoice = () => false, sink = "", calibrate = true, onEnd = () => {} }) {
      Object.assign(this, { mode, statusId, logId, accent, ownVoice, sink, calibrate, onEnd,
        running: false, queue: [], busy: false, playing: Promise.resolve(), history: [], session: crypto.randomUUID() });
    }
    say(text, bad = false) {
      $(this.statusId).textContent = text;
      $(this.statusId).className = "status" + (bad ? " bad" : "");
    }
    async start(stream) {
      this.stream = stream;
      this.ctx = new AudioContext();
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
          if (phrase) this.enqueue(phrase, this.ctx.sampleRate);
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
      this.stream?.getTracks().forEach((t) => t.stop());
      this.ctx?.close();
      this.stream = this.ctx = null;
      this.say(why);
      this.onEnd();
    }
    enqueue(frames, rate) {
      const pcm = new Float32Array(frames.reduce((n, f) => n + f.length, 0));
      let o = 0;
      for (const f of frames) { pcm.set(f, o); o += f.length; }
      this.queue.push({ pcm, rate, ended: performance.now() });
      if (this.queue.length > 4) this.queue.shift();  // falling behind: drop the oldest rather than lag further
      if (!this.busy) this.work();
    }
    async work() {
      this.busy = true;
      while (this.running && this.queue.length) {
        const item = this.queue.shift();
        this.say(`Converting a phrase${this.queue.length ? ` (${this.queue.length} more waiting)` : ""}…`);
        try {
          const form = new FormData();
          form.append("audio", await toWav16k(item.pcm, item.rate), "phrase.wav");
          form.append("accent", this.accent());
          form.append("session", this.session);
          form.append("own_voice", this.ownVoice() ? "1" : "0");
          form.append("mode", this.mode);
          const r = await fetch(API + "/api/live", { method: "POST", body: form });
          const body = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(body.detail || `The server said no (${r.status}).`);
          if (body.audio && this.running) {
            let behind = 0;  // from the end of the phrase to when listeners start hearing it
            this.playing = this.playing.then(() => { behind = (performance.now() - item.ended) / 1000; return this.play(body.audio); });
            await this.playing;
            this.log(body.text, behind);
            if (this.running) this.say(`Listening… ${body.voice}.`);
          } else if (this.running) this.say("Listening…");
        } catch (e) {
          if (this.running) this.say((e.message === "Failed to fetch" ? "Can't reach the Spasht server." : e.message) + " Still listening.", true);
        }
      }
      this.busy = false;
    }
    async play(src) {
      const el = new Audio();
      if (this.sink && CAN_ROUTE) await el.setSinkId(this.sink);
      el.src = src;
      await new Promise((resolve) => { el.onended = el.onerror = resolve; el.play().catch(resolve); });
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
  window.SpashtLive = { Segmenter, toWav16k, Runner, detectOS, showSetupFor };  // for testing in the browser console
})();
