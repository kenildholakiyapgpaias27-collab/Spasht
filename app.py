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

import threading
from pathlib import Path

import gradio as gr

from spasht import accents, asr, asr_wispr, config, voice_clone
from spasht.pipeline import PipelineError, convert_many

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
# Fonts load without blocking the first paint (media="print" swap).
HEAD = ('<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600..800'
        '&family=Instrument+Sans:wght@400;500;600&display=swap" media="print" onload="this.media=\'all\'">')


# Load the speech models in the background so the page opens instantly.
USING_WISPR = config.ASR_ENGINE == "wispr"


def _warm():
    if USING_WISPR:
        asr_wispr.warm_up()  # Wispr recommends warming before dictation
    asr.load()  # local Whisper is always loaded: it is the fallback
    voice_clone._vc()


def engine_chip() -> str:
    if USING_WISPR and asr_wispr.configured():
        return '<span class="sp-chip on">Voice-to-text: Wispr Flow</span>'
    if USING_WISPR:
        return '<span class="sp-chip warn">Wispr Flow selected but WISPR_API_KEY is missing · using Whisper</span>'
    return '<span class="sp-chip">Voice-to-text: Whisper (on this Mac)</span>'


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
    note, n = None, 0
    try:
        for aid, name, out, extra in convert_many(audio, picked):
            if aid is None:  # first item: which engine actually did speech-to-text
                heard_by = "Wispr Flow" if name == "wispr" else "Whisper"
                note = extra
                yield f"Heard by {heard_by}. 0 of {len(picked)} accents ready…" + (f"  \n⚠️ {note}" if note else ""), *updates
                continue
            n += 1
            i = next(k for k, a in enumerate(SLOTS) if a.id == aid)
            updates[i] = gr.update(visible=True, value=out, label=name)
            status = (f"{n} of {len(picked)} ready. Working on the next one…" if n < len(picked)
                      else f"Done. {len(picked)} accent{'s' if len(picked) > 1 else ''} ready, all in your voice. "
                           f"Speech-to-text by {heard_by}.")
            if note:
                status += f"  \n⚠️ {note}"
            yield status, *updates
    except PipelineError as e:
        raise gr.Error(str(e))


with gr.Blocks(title="Spasht") as demo:
    gr.HTML("""<div class="sp-head"><div class="sp-word">Spasht</div>
<div class="sp-tag">Record your voice once. Hear yourself in any accent you pick, still sounding like you.</div>
<div class="sp-chips">""" + engine_chip() + "</div></div>")

    with gr.Column(elem_classes="sp-card"):
        gr.HTML('<div class="sp-step"><b>1</b><h2>Record your voice</h2></div>')
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", show_label=False, waveform_options=WAVE)

    with gr.Column(elem_classes="sp-card"):
        gr.HTML('<div class="sp-step"><b>2</b><h2>Pick the accents you want</h2></div>')
        fast = gr.CheckboxGroup(FAST, value=DEFAULT, label="Quick accents", info="Each takes about as long as your recording")
        with gr.Accordion(f"More accents ({len(SLOW)})", open=False):
            slow = gr.CheckboxGroup(SLOW, value=[], show_label=False,
                                    info="Copied from real speakers. Slower: several minutes each for a 30-second recording.")

    go = gr.Button("Convert my voice", variant="primary", elem_classes="sp-go")
    status = gr.Markdown("", elem_classes="sp-status")

    with gr.Column(elem_classes="sp-card"):
        gr.HTML('<div class="sp-step"><b>3</b><h2>Your voice in each accent</h2></div>')
        with gr.Row(elem_classes="sp-grid"):
            players = [gr.Audio(label=a.name, type="filepath", interactive=False, visible=False,
                                elem_classes="sp-out", waveform_options=WAVE) for a in SLOTS]

    go.click(convert, [audio, fast, slow], [status, *players])


if __name__ == "__main__":
    _warm_thread.start()
    demo.launch(server_port=int(os.getenv("SPASHT_PORT", "7860")), theme=THEME,
                css_paths=[HERE / "ui" / "style.css"], head=HEAD, footer_links=[])
