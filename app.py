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

from spasht import accents, asr, asr_wispr, config, tts, voice_clone, workspace
from spasht.pipeline import PipelineError, convert_many, rehearse

log = logging.getLogger("spasht.app")

HERE = Path(__file__).parent

ALL = accents.all_accents()
FAST = [(a.name, a.id) for a in ALL if a.engine == "system"]
SLOW = [(a.label, a.id) for a in ALL if a.engine == "reference" and a.id != accents.CUSTOM]
DEFAULT = ["uk", "us", "au"]
SLOTS = [a for a in ALL if a.id != accents.CUSTOM]  # one result player per accent, shown when picked

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.amber,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    font=["Instrument Sans", "system-ui", "-apple-system", "sans-serif"],
).set(
    body_background_fill="#f3f5f6", body_background_fill_dark="#0e1418",
    block_background_fill="#ffffff", block_background_fill_dark="#151d23",
    block_border_color="#dde3e7", block_border_color_dark="#26323b",
    button_primary_background_fill="#e4a11b", button_primary_background_fill_dark="#f0b23a",
    button_primary_background_fill_hover="#d39314", button_primary_background_fill_hover_dark="#f5c159",
    button_primary_text_color="#1b1405", button_primary_text_color_dark="#1b1405",
    checkbox_label_background_fill_selected="#fbf0d6", checkbox_label_background_fill_selected_dark="#3a2d10",
    checkbox_label_border_color_selected="#e4a11b", checkbox_label_border_color_selected_dark="#f0b23a",
    block_title_text_weight="600",
)
# Everything is served from this computer: no web fonts or other outside requests.
HEAD = ('<meta name="theme-color" content="#e4a11b">'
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


def engine_chip() -> str:
    if USING_WISPR and asr_wispr.configured():
        return '<span class="sp-chip on">Voice-to-text: Wispr Flow</span>'
    if USING_WISPR:
        return '<span class="sp-chip warn">Wispr Flow selected but WISPR_API_KEY is missing · using Whisper</span>'
    return '<span class="sp-chip">Voice-to-text: Whisper (on this computer)</span>'


_warm_thread = threading.Thread(target=_warm, daemon=True)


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


# Gradio copies recordings and results into its own cache; delete those on the same schedule as ours.
_KEEP = max(60, int(config.KEEP_MINUTES * 60))

with gr.Blocks(title="Spasht", delete_cache=(60, _KEEP)) as demo:
    gr.HTML("""<div class="sp-head"><div class="sp-word">Spasht</div>
<div class="sp-tag">Record your voice once. Hear yourself in any accent you pick, still sounding like you.</div>
<div class="sp-chips">""" + engine_chip() +
            '<button id="sp-install" class="sp-install" type="button" hidden>Install app</button></div></div>')

    with gr.Column(elem_classes="sp-card"):
        gr.HTML('<div class="sp-step"><b>1</b><h2>Record your voice</h2></div>')
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", show_label=False)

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
                                elem_classes="sp-out") for a in SLOTS]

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
    app = server.build(demo, settings, theme=THEME, css_paths=[HERE / "ui" / "style.css"], head=HEAD)
    print(f"\n  Spasht is starting at {settings.url}\n", flush=True)
    try:
        server.run(app, settings)
    finally:
        stop.set()
