// Spasht front end: record or upload, pick accents, stream results from the backend's /api.
"use strict";

const API = String(window.SPASHT_API_URL || "").replace(/\/+$/, "");
const $ = (id) => document.getElementById(id);
const state = { wav: null, ready: false, busy: false, recorder: null, chunks: [], started: 0, tick: null };

// ---------- backend connection ----------
function setServer(text, kind) {
  const el = $("server");
  el.textContent = text;
  el.className = "server " + kind;
}

async function connect() {
  const started = Date.now();
  for (;;) {
    try {
      const r = await fetch(API + "/api/health", { cache: "no-store" });
      if (r.ok) {
        const h = await r.json();
        setServer(h.ready ? "Spasht is ready." : "Spasht is loading its speech models. You can record meanwhile.", h.ready ? "ok" : "wait");
        await loadAccents();
        state.ready = true;
        updateButton();
        if (!h.ready) waitUntilWarm();
        return;
      }
    } catch (_) { /* asleep or unreachable: keep trying for a while */ }
    const waited = (Date.now() - started) / 1000;
    if (waited > 240) {
      setServer("Can't reach the Spasht server. Reload the page to try again.", "bad");
      return;
    }
    setServer("Waking up the Spasht server. Free servers sleep when nobody uses them, so this can take a minute or two…", "wait");
    await new Promise((res) => setTimeout(res, 5000));
  }
}

async function waitUntilWarm() {
  for (let i = 0; i < 120; i++) {
    await new Promise((res) => setTimeout(res, 5000));
    try {
      const h = await (await fetch(API + "/api/health", { cache: "no-store" })).json();
      if (h.ready) return setServer("Spasht is ready.", "ok");
    } catch (_) { /* try again */ }
  }
}

// The server's list wins (it may have new accents); the built-in one (accents.js) shows until then.
async function loadAccents() {
  try {
    const r = await fetch(API + "/api/accents");
    if (r.ok) showAccents(await r.json());
  } catch (_) { /* keep the built-in list */ }
}

function showAccents(data) {
  const ticked = state.shown ? new Set(picked()) : null;  // keep the user's choices when the list is replaced
  state.shown = true;
  const chip = (a, on) => {
    const label = document.createElement("label");
    label.className = "chip";
    const box = Object.assign(document.createElement("input"), { type: "checkbox", value: a.id, checked: on });
    box.addEventListener("change", updateButton);
    const text = document.createElement("span");
    text.textContent = a.name;
    if (a.about) text.title = a.about;
    label.append(box, text);
    return label;
  };
  const on = (a, byDefault) => (ticked ? ticked.has(a.id) : byDefault);
  $("quick").replaceChildren(...data.quick.map((a) => chip(a, on(a, data.default.includes(a.id)))));
  $("more").replaceChildren(...data.more.map((a) => chip(a, on(a, false))));
  $("more-box").hidden = data.more.length === 0;
  updateButton();
}

const picked = () => [...document.querySelectorAll("#quick input:checked, #more input:checked")].map((b) => b.value);

function updateButton() {
  $("go").disabled = !(state.ready && state.wav && picked().length && !state.busy && !state.recorder);
  // Say why the button is grey, instead of leaving people guessing.
  if (state.busy || state.recorder) return;
  const why = !state.ready ? (state.wav ? "Your recording is ready. Converting starts as soon as the Spasht server is reachable (see the line under the title)." : "")
            : !state.wav ? "Record your voice or upload a file first."
            : !picked().length ? "Tick at least one accent." : "";
  if (why || $("status").dataset.hint) {
    status(why);
    $("status").dataset.hint = why ? "1" : "";
  }
}

// ---------- recording ----------
$("rec").addEventListener("click", async () => {
  if (state.recorder) return state.recorder.stop();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
  } catch (e) {
    return status("Spasht can't use your microphone. Allow microphone access in the browser, or upload a file instead.", true);
  }
  const rec = new MediaRecorder(stream);
  state.recorder = rec;
  state.chunks = [];
  rec.ondataavailable = (e) => e.data.size && state.chunks.push(e.data);
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    clearInterval(state.tick);
    state.recorder = null;
    $("rec").setAttribute("aria-pressed", "false");
    $("rec-label").textContent = "Record again";
    await useAudio(new Blob(state.chunks, { type: rec.mimeType }));
  };
  rec.start();
  state.started = Date.now();
  state.tick = setInterval(showTime, 250);
  showTime();
  $("rec").setAttribute("aria-pressed", "true");
  $("rec-label").textContent = "Stop";
  status("");
  updateButton();
});

function showTime() {
  const s = Math.floor((Date.now() - state.started) / 1000);
  $("timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  if (s >= 180 && state.recorder) state.recorder.stop();  // the server accepts up to 3 minutes
}

$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f) await useAudio(f);
  e.target.value = "";
});

// Any recording or file becomes 16 kHz mono WAV in the browser: small to send, and every server can read it.
async function useAudio(blob) {
  try {
    state.wav = await toWav16k(await blob.arrayBuffer());
  } catch (e) {
    state.wav = null;
    updateButton();
    return status("That file couldn't be read as audio. Try a WAV, MP3 or M4A file.", true);
  }
  const player = $("mine");
  if (player.src) URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(state.wav);
  player.hidden = false;
  status("");
  updateButton();
}

async function toWav16k(buffer) {
  const ctx = new AudioContext();
  let decoded;
  try { decoded = await ctx.decodeAudioData(buffer); } finally { ctx.close(); }
  const rate = 16000;
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * rate), rate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start();
  const pcm = (await offline.startRendering()).getChannelData(0);
  const out = new DataView(new ArrayBuffer(44 + pcm.length * 2));
  const text = (o, s) => [...s].forEach((c, i) => out.setUint8(o + i, c.charCodeAt(0)));
  text(0, "RIFF"); out.setUint32(4, 36 + pcm.length * 2, true); text(8, "WAVE");
  text(12, "fmt "); out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
  out.setUint32(24, rate, true); out.setUint32(28, rate * 2, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
  text(36, "data"); out.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) out.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i])) * 0x7fff, true);
  return new Blob([out], { type: "audio/wav" });
}

// ---------- converting ----------
function status(text, bad = false) {
  $("status").textContent = text;
  $("status").className = "status" + (bad ? " bad" : "");
}

$("go").addEventListener("click", async () => {
  const accents = picked();
  state.busy = true;
  updateButton();
  $("results").replaceChildren();
  $("results-card").hidden = false;
  status("Turning your speech into text…");
  const form = new FormData();
  form.append("audio", state.wav, "recording.wav");
  form.append("accents", accents.join(","));
  let done = 0;
  const notes = [];
  try {
    const r = await fetch(API + "/api/convert", { method: "POST", body: form });
    if (!r.ok) {
      let msg = `The server said no (${r.status}).`;
      try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
      throw new Error(msg);
    }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf = "";
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      buf += value;
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "heard") {
          if (ev.note) notes.push(ev.note);
          status(`Heard you. 0 of ${accents.length} accents ready…`);
        } else if (ev.type === "result" || ev.type === "failed") {
          done++;
          addResult(ev);
          status(`${done} of ${accents.length} ready.` + (done < accents.length ? " Working on the next one…" : ""));
        } else if (ev.type === "done") {
          status(`Done. ${ev.ready} of ${ev.total} accent${ev.total > 1 ? "s" : ""} ready.` +
                 (notes.length ? "\n⚠️ " + notes.join("\n⚠️ ") : ""));
        } else if (ev.type === "error") {
          throw new Error(ev.message);
        }
      }
    }
  } catch (e) {
    status(e.message === "Failed to fetch" ? "Lost the connection to the Spasht server. Try again." : e.message, true);
    if (!$("results").children.length) $("results-card").hidden = true;
  } finally {
    state.busy = false;
    updateButton();
  }
});

function addResult(ev) {
  const box = document.createElement("div");
  const title = document.createElement("h3");
  title.textContent = ev.name;
  box.append(title);
  if (ev.type === "failed") {
    box.className = "result failed";
    box.append(document.createTextNode(ev.reason || "This accent didn't work this time."));
  } else {
    box.className = "result";
    const link = Object.assign(document.createElement("a"), { href: ev.audio, download: `spasht-${ev.id}.wav`, textContent: "Download" });
    title.append(link);
    box.append(Object.assign(document.createElement("audio"), { controls: true, src: ev.audio }));
  }
  $("results").append(box);
}

if (window.SPASHT_ACCENTS) showAccents(window.SPASHT_ACCENTS);  // show the choices straight away
if (!API) setServer("This page isn't connected to a Spasht server yet (SPASHT_API_URL is not set).", "bad");
else connect();
