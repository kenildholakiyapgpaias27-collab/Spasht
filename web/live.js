// Live mode for Google Meet, in the browser: your mic -> phrases at pauses -> server (/api/live) ->
// the reply is played into a virtual microphone (BlackHole, VB-Cable) that Meet uses as its mic.
// Same phrase detector as spasht/live.py. Needs Chrome or Edge (HTMLMediaElement.setSinkId).
"use strict";

(() => {
  const API = String(window.SPASHT_API_URL || "").replace(/\/+$/, "");
  const $ = (id) => document.getElementById(id);
  const VIRTUAL = /blackhole|vb-?cable|cable (input|output)|virtual|loopback|soundflower|null sink|pipewire/i;
  const CAN_ROUTE = "setSinkId" in HTMLMediaElement.prototype;
  const live = { running: false, stream: null, ctx: null, queue: [], busy: false, playing: Promise.resolve(),
                 session: null, history: [] };

  // ---------- phrase detector (a port of Segmenter in spasht/live.py) ----------
  class Segmenter {
    constructor(sr, { endSilence = 0.6, minSpeech = 0.45, maxPhrase = 12, preRoll = 0.3, minLevel = 0.006 } = {}) {
      this.frame = Math.round(sr * 0.03);
      const fps = sr / this.frame;
      Object.assign(this, { endFrames: Math.round(endSilence * fps), minFrames: Math.round(minSpeech * fps),
        maxFrames: Math.round(maxPhrase * fps), pre: Math.round(preRoll * fps), minLevel, noise: minLevel,
        calibrate: Math.round(0.45 * fps), buf: [], ring: [], speech: 0, quiet: 0, active: false });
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

  // ---------- devices ----------
  async function findDevices() {
    try {  // device names are only shown after the browser has been allowed to use the microphone
      const s = await navigator.mediaDevices.getUserMedia({ audio: true });
      s.getTracks().forEach((t) => t.stop());
    } catch (_) {
      return say("Allow microphone access in the browser so Spasht can list your devices.", true);
    }
    const all = await navigator.mediaDevices.enumerateDevices();
    const fill = (select, kind, prefer) => {
      const list = all.filter((d) => d.kind === kind && d.deviceId !== "communications");
      const keep = select.value;
      select.replaceChildren(...list.map((d) => new Option(d.label || "Unnamed device", d.deviceId)));
      const pick = list.find((d) => d.deviceId === keep) || list.find(prefer) || null;
      if (pick) select.value = pick.deviceId;
      return list;
    };
    fill($("live-in"), "audioinput", (d) => d.deviceId === "default" && !VIRTUAL.test(d.label)) ;
    if (VIRTUAL.test($("live-in").selectedOptions[0]?.text || "")) {  // never listen to the virtual mic itself
      const real = [...$("live-in").options].find((o) => !VIRTUAL.test(o.text));
      if (real) $("live-in").value = real.value;
    }
    const outs = fill($("live-out"), "audiooutput", (d) => VIRTUAL.test(d.label));
    const virtual = outs.some((d) => VIRTUAL.test(d.label));
    say(virtual ? "Found your virtual microphone. Pick an accent and press Start live."
                : "⚠️ No virtual microphone found. Install BlackHole (Mac) or VB-Cable (Windows), restart, then press Find devices.",
        !virtual);
  }

  // ---------- accents ----------
  function showAccents() {
    const quick = (window.SPASHT_ACCENTS && window.SPASHT_ACCENTS.quick) || [];
    $("live-accents").replaceChildren(...quick.map((a) => {
      const label = document.createElement("label");
      label.className = "chip";
      const radio = Object.assign(document.createElement("input"), { type: "radio", name: "live-accent", value: a.id, checked: a.id === "uk" });
      const text = document.createElement("span");
      text.textContent = a.name;
      label.append(radio, text);
      return label;
    }));
  }
  const accent = () => document.querySelector('input[name="live-accent"]:checked')?.value;

  // ---------- running ----------
  function say(text, bad = false) {
    $("live-status").textContent = text;
    $("live-status").className = "status" + (bad ? " bad" : "");
  }

  async function start() {
    if (!API) return say("This page isn't connected to a Spasht server yet.", true);
    if (!accent()) return say("Pick an accent first.", true);
    const out = $("live-out").value;
    if (!out) return say("Press Find devices and choose your virtual microphone first.", true);
    if (!VIRTUAL.test($("live-out").selectedOptions[0]?.text || "") &&
        !confirm("The output you picked doesn't look like a virtual microphone, so Meet won't hear it. Start anyway?")) return;
    try {
      live.stream = await navigator.mediaDevices.getUserMedia({ audio: {
        deviceId: $("live-in").value ? { exact: $("live-in").value } : undefined,
        echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    } catch (_) {
      return say("Spasht can't use that microphone. Allow microphone access, or pick another one.", true);
    }
    live.ctx = new AudioContext();
    const tap = "class Tap extends AudioWorkletProcessor{process(i){const c=i[0][0];if(c)this.port.postMessage(c.slice(0));return true}}registerProcessor('spasht-tap',Tap)";
    await live.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([tap], { type: "text/javascript" })));
    const node = new AudioWorkletNode(live.ctx, "spasht-tap");
    const seg = new Segmenter(live.ctx.sampleRate);
    let pending = new Float32Array(0);
    node.port.onmessage = ({ data }) => {
      if (!live.running) return;
      const joined = new Float32Array(pending.length + data.length);
      joined.set(pending); joined.set(data, pending.length);
      let i = 0;
      for (; i + seg.frame <= joined.length; i += seg.frame) {
        const phrase = seg.feed(joined.slice(i, i + seg.frame));
        if (phrase) enqueue(phrase, live.ctx.sampleRate);
      }
      pending = joined.slice(i);
    };
    live.ctx.createMediaStreamSource(live.stream).connect(node);
    live.session = crypto.randomUUID();
    live.running = true;
    live.out = out;
    live.history = [];
    $("live-log").replaceChildren();
    setRunning(true);
    say("Listening… say something. (The first phrase takes longer while the server warms up.)");
  }

  function stop() {
    live.running = false;
    live.queue = [];
    live.stream?.getTracks().forEach((t) => t.stop());
    live.ctx?.close();
    live.stream = live.ctx = null;
    setRunning(false);
    say("Stopped.");
  }

  function setRunning(on) {
    $("live-start").disabled = on;
    $("live-stop").disabled = !on;
    for (const id of ["live-in", "live-out", "live-own", "live-find"]) $(id).disabled = on;
    document.querySelectorAll('input[name="live-accent"]').forEach((r) => (r.disabled = on));
  }

  function enqueue(frames, rate) {
    const pcm = new Float32Array(frames.reduce((n, f) => n + f.length, 0));
    let o = 0;
    for (const f of frames) { pcm.set(f, o); o += f.length; }
    live.queue.push({ pcm, rate, ended: performance.now() });
    if (!live.busy) work();
  }

  async function work() {
    live.busy = true;
    while (live.running && live.queue.length) {
      const item = live.queue.shift();
      say(`Converting a phrase${live.queue.length ? ` (${live.queue.length} more waiting)` : ""}…`);
      try {
        const form = new FormData();
        form.append("audio", await toWav16k(item.pcm, item.rate), "phrase.wav");
        form.append("accent", accent());
        form.append("session", live.session);
        form.append("own_voice", $("live-own").checked ? "1" : "0");
        const r = await fetch(API + "/api/live", { method: "POST", body: form });
        const body = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(body.detail || `The server said no (${r.status}).`);
        if (body.audio && live.running) {
          live.playing = live.playing.then(() => play(body.audio));
          await live.playing;
          const delay = (performance.now() - item.ended) / 1000;
          live.history = [{ text: body.text, delay }, ...live.history].slice(0, 5);
          $("live-log").replaceChildren(...live.history.map((h) => {
            const li = document.createElement("li");
            li.append(Object.assign(document.createElement("span"), { textContent: h.text }),
                      Object.assign(document.createElement("span"), { textContent: `${h.delay.toFixed(1)} s behind` }));
            return li;
          }));
          if (live.running) say(`Listening… ${body.voice}.`);
        } else if (live.running) say("Listening…");
      } catch (e) {
        if (live.running) say((e.message === "Failed to fetch" ? "Can't reach the Spasht server." : e.message) +
                               " Still listening.", true);
      }
    }
    live.busy = false;
  }

  async function play(src) {
    const el = new Audio();
    await el.setSinkId(live.out);
    el.src = src;
    await new Promise((resolve) => { el.onended = el.onerror = resolve; el.play().catch(resolve); });
  }

  // Float32 PCM at the microphone's rate -> 16 kHz mono 16-bit WAV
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

  // ---------- wire up ----------
  showAccents();
  if (!CAN_ROUTE) {
    $("live-unsupported").hidden = false;
    for (const id of ["live-in", "live-out", "live-find", "live-start", "live-own"]) $(id).disabled = true;
  }
  $("live-find").addEventListener("click", findDevices);
  $("live-start").addEventListener("click", start);
  $("live-stop").addEventListener("click", stop);
  navigator.mediaDevices?.addEventListener?.("devicechange", () => { if (!live.running && $("live-out").options.length) findDevices(); });
  window.SpashtLive = { Segmenter, toWav16k, live };  // for testing in the browser console
})();
