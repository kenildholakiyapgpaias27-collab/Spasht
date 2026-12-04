"""Spasht: record your voice, pick accents, hear yourself in each one."""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no phone-home calls at startup


def _load_env_file(path) -> None:
    """Read KEY=value lines from .env (e.g. SPASHT_ASR, WISPR_API_KEY). Real environment variables win."""
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except OSError:
        pass


_load_env_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

import logging
import sys
import threading
from pathlib import Path

import gradio as gr

from spasht import accents, asr, asr_wispr, config, live, tts, voice_clone, workspace
from spasht.security import is_loopback
from spasht.pipeline import PipelineError, convert_many, rehearse

log = logging.getLogger("spasht.app")

HERE = Path(__file__).parent

ALL = accents.all_accents()
FAST = [(a.name, a.id) for a in ALL if a.engine == "system"]
SLOW = [(a.label, a.id) for a in ALL if a.engine == "reference" and a.id != accents.CUSTOM]
DEFAULT = ["uk", "us", "au"]
SLOTS = [a for a in ALL if a.id != accents.CUSTOM]  # one result player per accent, shown when picked

# Palette: peacock and saffron. Deep teal text, peacock actions, saffron highlights.
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    font=["Instrument Sans", "system-ui", "-apple-system", "sans-serif"],
).set(
    body_background_fill="#F6F8F7", body_background_fill_dark="#0B1A1E",
    body_text_color="#0B3C49", body_text_color_dark="#E6F0F0",
    body_text_color_subdued="#4E6B72", body_text_color_subdued_dark="#9DB6BA",
    block_background_fill="#FFFFFF", block_background_fill_dark="#10262B",
    block_border_color="#D7E3E3", block_border_color_dark="#1E3A40",
    block_label_text_color="#4E6B72", block_label_text_color_dark="#9DB6BA",
    block_title_text_color="#0B3C49", block_title_text_color_dark="#E6F0F0",
    button_primary_background_fill="#0E7C86", button_primary_background_fill_dark="#2BB3BE",
    button_primary_background_fill_hover="#0B6670", button_primary_background_fill_hover_dark="#4CC6CF",
    button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#06262C",
    checkbox_label_background_fill="#EEF3F3", checkbox_label_background_fill_dark="#16323A",
    checkbox_label_background_fill_hover="#E3EEEE", checkbox_label_background_fill_hover_dark="#1B3B44",
    checkbox_label_background_fill_selected="#DDEFEF", checkbox_label_background_fill_selected_dark="#123A40",
    checkbox_label_border_color_selected="#0E7C86", checkbox_label_border_color_selected_dark="#2BB3BE",
    checkbox_background_color_selected="#0E7C86", checkbox_background_color_selected_dark="#2BB3BE",
    checkbox_border_color_selected="#0E7C86", checkbox_border_color_selected_dark="#2BB3BE",
    slider_color="#F29F05", slider_color_dark="#F5B13D",
    block_title_text_weight="600",
)
WAVE = gr.WaveformOptions(waveform_color="#9CC9CC", waveform_progress_color="#F29F05")
# Everything is served from this computer: no web fonts or other outside requests.
HEAD = ('<meta name="theme-color" content="#0E7C86">'
        '<meta name="mobile-web-app-capable" content="yes">'
        '<meta name="apple-mobile-web-app-title" content="Spasht">'
        '<link rel="apple-touch-icon" href="/icons/icon-192.png">'
        '<script src="/pwa.js" defer></script>')


# Load the speech models in the background so the page opens instantly.
USING_WISPR = config.ASR_ENGINE == "wispr"


def _warm():
    steps = [asr.load,  # local Whisper is always loaded: it is the fallback
             lambda: tts.load_quick_engine(DEFAULT), voice_clone._vc, rehearse]
    if USING_WISPR:
        steps.insert(0, asr_wispr.warm_up)  # Wispr recommends warming before dictation
    for step in steps:
        try:
            step()
        except Exception:  # e.g. offline on first run: the conversion retries and tells the user
            log.exception("Getting ready failed; it will be tried again when needed.")


def _sweep_forever(stop: threading.Event):
    while not stop.wait(60):
        workspace.sweep()


_warm_thread = threading.Thread(target=_warm, daemon=True)


# Logo "global voice": three sound bars (your voice in saffron) inside a globe ring. Inline SVG so its colours
# follow the theme variables in ui/style.css (deep teal on light, light lettering on dark).
_LOGO_SVG = """<svg class="sp-logo-svg" viewBox="0 0 268 76" role="img" aria-label="Spasht">
 <circle cx="38" cy="38" r="33" fill="none" class="lg-ring" stroke-width="3.5"/>
 <g stroke-linecap="round" stroke-width="8">
  <line x1="24" y1="29" x2="24" y2="47" class="lg-ink"/>
  <line x1="38" y1="16" x2="38" y2="60" class="lg-gold"/>
  <line x1="52" y1="29" x2="52" y2="47" class="lg-ink"/>
 </g>
 <text x="86" y="52" class="lg-word">Spasht</text>
</svg>"""


def _bars(n: int, seed: float) -> str:
    import math
    out = []
    for i in range(n):
        edge = min(i, n - 1 - i)
        h = 4 + edge * 3 if edge < 3 else 8 + abs(math.sin((i + seed) * 1.7)) * 20
        out.append(f'<i style="height:{h:.0f}px;animation-delay:{-(i % 7) * 0.13:.2f}s"></i>')
    return "".join(out)


# Hero: the hook on the left, the accent flow (Indian accent -> mic -> international accent) on the right.
HERO = f"""<div class="sp-hero">
 <div class="sp-hero-text">
  <h1 class="sp-logo">{_LOGO_SVG}</h1>
  <h2 class="sp-hook"><span>Your English.</span><span>Your Voice.</span><span class="gold">A Global Accent.</span></h2>
  <p class="sp-lede">Transform your Indian English accent into a natural-sounding international accent in real time.</p>
  <p class="sp-lede">Speak confidently in global conversations while keeping your original voice and personality.</p>
  <button id="sp-install" class="sp-install" type="button" hidden>Install app</button>
 </div>
 <div class="sp-stage" aria-hidden="true">
  <div class="sp-globe"></div>
  <svg class="sp-orbit" viewBox="0 0 100 80" preserveAspectRatio="none">
   <ellipse cx="50" cy="42" rx="49" ry="17" fill="none" stroke="currentColor" stroke-opacity="0.3" stroke-width="0.3" transform="rotate(-14 50 42)"/>
   <ellipse cx="52" cy="44" rx="44" ry="26" fill="none" stroke="currentColor" stroke-opacity="0.2" stroke-width="0.3" transform="rotate(18 52 44)"/>
  </svg>
  <div class="sp-flow">
   <div class="sp-pill"><div class="lbl"><span class="sp-flag"></span>Indian Accent</div><div class="sp-bars">{_bars(18, 1)}</div></div>
   <span class="sp-arrow">···→</span>
   <div class="sp-mic"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="2" width="6" height="12" rx="3" fill="currentColor"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v3"/><path d="M8.5 21h7"/></svg></div>
   <span class="sp-arrow">···→</span>
   <div class="sp-pill"><div class="lbl"><svg class="sp-globe-ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.6 2.6 2.6 15.4 0 18M12 3c-2.6 2.6-2.6 15.4 0 18"/></svg>International Accent</div><div class="sp-bars out">{_bars(18, 4)}</div></div>
  </div>
 </div>
</div>"""


def convert(audio, fast, slow):
    picked = list(fast or []) + list(slow or [])
    if not audio:
        raise gr.Error("Record your voice first: press the microphone, speak, then press stop.")
    if not picked:
        raise gr.Error("Tick at least one accent.")
    if _warm_thread.is_alive():
        _warm_thread.join()

    updates = [gr.update(visible=False, value=None) for _ in SLOTS]
    heard_by = "Wispr Flow" if USING_WISPR and asr_wispr.configured() else "Whisper"
    yield f"Turning your speech into text with {heard_by}…", *updates
    note, n, failed = None, 0, []
    try:
        for aid, name, out, extra in convert_many(audio, picked):
            if aid is None:  # first item: which engine actually did speech-to-text
                heard_by = "Wispr Flow" if name == "wispr" else "Whisper"
                note = extra
                yield f"Heard by {heard_by}. 0 of {len(picked)} accents ready…" + (f"  \n⚠️ {note}" if note else ""), *updates
                continue
            n += 1
            if out is None:
                failed.append(f"{name}: {extra}")
            else:
                i = next(k for k, a in enumerate(SLOTS) if a.id == aid)
                updates[i] = gr.update(visible=True, value=out, label=name)
            ready = n - len(failed)
            status = (f"{ready} of {len(picked)} ready. Working on the next one…" if n < len(picked)
                      else f"Done. {ready} of {len(picked)} accent{'s' if len(picked) > 1 else ''} ready. "
                           f"Speech-to-text by {heard_by}.")
            for problem in failed:
                status += f"  \n⚠️ {problem}"
            if note:
                status += f"  \n⚠️ {note}"
            yield status, *updates
    except PipelineError as e:
        raise gr.Error(str(e))


# ---------- live mode (Google Meet, Zoom, Teams) ----------
# It uses the microphone of the computer running Spasht, so it is offered only when Spasht is local.
LIVE_ALLOWED = is_loopback(os.getenv("SPASHT_HOST", "127.0.0.1"))
LIVE_HELP = ("Talk normally, and Spasht says each phrase in your chosen accent into a **virtual microphone** that Google "
             "Meet listens to. It can't be instant: listeners hear each phrase a little after you say it, and the "
             "delay for each one is shown below. **Use headphones**, or Spasht will also pick up the other people.  \n"
             "**First time:** install **VB-Cable** (Windows, vb-audio.com/Cable), **BlackHole 2ch** (macOS, "
             "existential.audio/blackhole) or a PipeWire null sink (Linux), then press **Refresh**.  \n"
             "**In Google Meet:** open **Settings → Audio → Microphone** and pick the virtual microphone "
             "(with VB-Cable, that's **CABLE Output**). Press **Sound check** and watch Meet's microphone level move.")
_live = {"session": None}
_live_lock = threading.Lock()


NO_VIRTUAL = "⚠️ No virtual microphone found, so Google Meet can't hear Spasht yet. Install one (see above), then press Refresh."


def _live_running() -> bool:
    return bool(_live["session"] and _live["session"].running)


def _audio_choices(refresh: bool = False):
    """(output choices, picked output, microphone choices)"""
    try:
        d = live.devices(refresh)
    except Exception as e:  # no audio system available
        log.warning("Audio devices unavailable: %s", e)
        return [], None, []
    pick = d["virtual"][0] if d["virtual"] else None
    labels = [(f"{n}  · virtual mic" if n in d["virtual"] else n, n) for n in d["outputs"]]
    return labels, pick, d["inputs"]


def live_refresh():
    with _live_lock:
        if _live_running():
            raise gr.Error("Press Stop before refreshing the devices.")
        labels, pick, mics = _audio_choices(refresh=True)
    return gr.update(choices=labels, value=pick), gr.update(choices=mics, value=None), "" if pick else NO_VIRTUAL


def live_start(output, mic, accent, own_voice):
    if not output:
        raise gr.Error("Pick the virtual microphone to send your voice to.")
    with _live_lock:
        if _live_running():
            raise gr.Error("Live mode is already running. Press Stop first.")
        if _warm_thread.is_alive():
            _warm_thread.join()
        sample = str(config.PROFILE_PATH) if own_voice and config.PROFILE_PATH.exists() else None
        _live["session"] = live.LiveSession(accent, output=output, input=mic or None, own_voice=bool(own_voice),
                                            voice_sample=sample).start()
    return live_render(), gr.update(active=True)


def live_check(output, accent):
    if not output:
        raise gr.Error("Pick the virtual microphone first.")
    with _live_lock:
        if _live_running():
            raise gr.Error("Press Stop before the sound check.")
        try:
            live.sound_check(output, accent)
        except Exception as e:
            log.exception("Sound check failed")
            raise gr.Error(live.friendly(e))
    return ("Sound check finished. If the microphone level in Google Meet moved, Meet can hear Spasht. "
            "If it didn't, check which microphone Meet is using.")


def live_stop():
    with _live_lock:
        if _live["session"]:
            _live["session"].stop()
    return live_render(), gr.update(active=False)


def live_render() -> str:
    s = _live["session"]
    if s is None:
        return ""
    st = s.status
    head = {"starting": "Starting…", "listening": "🟢 Live: listening", "converting": "🟢 Live: converting a phrase…",
            "stopped": "Stopped.", "error": "⚠️ Live mode stopped"}.get(st.state, st.state)
    lines = [f"**{head}**" + (f" · {st.voice}" if st.voice and st.state not in ("stopped", "error") else "")]
    if st.error:
        lines.append(st.error)
    if st.state in ("listening", "converting"):
        bars = min(10, round(st.level * 20))
        lines.append("Microphone " + "▮" * bars + "▯" * (10 - bars))
    if st.skipped:
        lines.append(f"⚠️ {st.skipped} phrase(s) skipped: this computer couldn't keep up. Try the stock voice, "
                     "plug in the charger, or pause between sentences.")
    for text, delay in reversed(st.history):
        lines.append(f"`{delay:.1f}s` {text}")
    if st.state in ("listening", "converting") and not st.history:
        lines.append("Say something. Each phrase plays into the virtual microphone after a short pause.")
    return "  \n".join(lines)


def live_tick():
    s = _live["session"]
    still = bool(s and s.running)
    return live_render(), gr.update(active=still)


# Gradio copies recordings and results into its own cache; delete those on the same schedule as ours.
_KEEP = max(60, int(config.KEEP_MINUTES * 60))

with gr.Blocks(title="Spasht", delete_cache=(60, _KEEP)) as demo:
    gr.HTML(HERO)

    with gr.Column(elem_classes="sp-card"):
        gr.HTML('<div class="sp-step"><b>1</b><h2>Record your voice</h2></div>')
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", show_label=False, waveform_options=WAVE)

    with gr.Column(elem_classes="sp-card"):
        gr.HTML('<div class="sp-step"><b>2</b><h2>Pick the accents you want</h2></div>')
        fast = gr.CheckboxGroup(FAST, value=DEFAULT, label="Quick accents", info="The fastest option")
        with gr.Accordion(f"More accents ({len(SLOW)})", open=False):
            slow = gr.CheckboxGroup(SLOW, value=[], show_label=False,
                                    info="Copied from real speakers. Slower, and the first use downloads about 3 GB.")

    go = gr.Button("Convert my voice", variant="primary", elem_classes="sp-go")
    status = gr.Markdown("", elem_classes="sp-status")

    with gr.Column(elem_classes="sp-card"):
        gr.HTML('<div class="sp-step"><b>3</b><h2>Your voice in each accent</h2></div>')
        with gr.Row(elem_classes="sp-grid"):
            players = [gr.Audio(label=a.name, type="filepath", interactive=False, visible=False,
                                elem_classes="sp-out", waveform_options=WAVE) for a in SLOTS]

    if LIVE_ALLOWED:
        with gr.Column(elem_classes="sp-card"):
            gr.HTML('<div class="sp-step"><b>4</b><h2>Live in Google Meet</h2></div>')
            gr.Markdown(LIVE_HELP, elem_classes="sp-live-help")
            _labels, _pick, _mics = _audio_choices()
            with gr.Row(equal_height=False, elem_classes="sp-live-row"):
                live_out = gr.Dropdown(_labels, value=_pick, label="Send my voice to", scale=4,
                                       info="The virtual microphone you pick in Google Meet")
                live_ref = gr.Button("Refresh", size="sm", scale=0, min_width=96, elem_classes="sp-live-refresh")
            live_note = gr.Markdown("" if _pick else NO_VIRTUAL)
            live_mic = gr.Dropdown(_mics, value=None, label="My microphone",
                                   info="Leave empty to use this computer's usual microphone (never a virtual cable)")
            live_accent = gr.Radio(FAST, value="uk", label="Accent", info="Quick accents only: the others are too slow for live use")
            live_own = gr.Checkbox(False, label="Speak in my own voice (a little slower)")
            with gr.Row():
                live_go = gr.Button("Start live", variant="primary")
                live_test = gr.Button("Sound check")
                live_end = gr.Button("Stop")
            live_status = gr.Markdown("", elem_classes="sp-live-status")
            live_timer = gr.Timer(1.0, active=False)
        live_ref.click(live_refresh, None, [live_out, live_mic, live_note], api_visibility="private")
        live_go.click(live_start, [live_out, live_mic, live_accent, live_own], [live_status, live_timer],
                      api_visibility="private")
        live_test.click(live_check, [live_out, live_accent], live_status, api_visibility="private")
        live_end.click(live_stop, None, [live_status, live_timer], api_visibility="private")
        live_timer.tick(live_tick, None, [live_status, live_timer], api_visibility="private")

    # One conversion at a time: the models share one GPU. A few more may wait; the rest are told to try later.
    go.click(convert, [audio, fast, slow], [status, *players], concurrency_limit=1, api_visibility="private")

demo.queue(max_size=8, default_concurrency_limit=1)


if __name__ == "__main__":
    from spasht import server
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = server.Settings.from_env()
    except server.ConfigError as e:
        sys.exit(f"Spasht did not start: {e}")
    stop = threading.Event()
    _warm_thread.start()
    threading.Thread(target=_sweep_forever, args=(stop,), daemon=True).start()
    from spasht import api  # JSON API for the Vercel front end (web/); browsers may call it only from SPASHT_CORS_ORIGINS
    app = server.build(demo, settings, api=lambda a: api.add_routes(a, is_ready=lambda: not _warm_thread.is_alive()),
                       theme=THEME, css_paths=[HERE / "ui" / "style.css"], head=HEAD)
    print(f"\n  Spasht is starting at {settings.url}\n", flush=True)
    try:
        server.run(app, settings)
    finally:
        stop.set()
