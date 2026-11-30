<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img src="docs/logo-light.png" alt="Spasht" width="320">
  </picture>
</p>

<h3 align="center">Your English. Your Voice. A Global Accent.</h3>

<p align="center">Record your voice once. Hear yourself in any accent you pick, still sounding like you.</p>

<p align="center"><img src="docs/screenshot.png" alt="The Spasht app: record your voice, pick accents, convert" width="900"></p>

Spasht (स्पष्ट, "clear") is a student project built for the Scaler × Wispr competition. It helps Indian professionals who
speak with clients abroad: you speak naturally in your own accent, and Spasht gives back the same words in British,
American, Australian or 30 other accents, in **your own voice**.

## How it works

```
your recording ─► voice-to-text ─► speak it in the chosen accent ─► make it sound like you ─► one clip per accent
                  Whisper (local)    macOS voices / Chatterbox        Chatterbox voice
                  or Wispr Flow API  copying a real speaker           conversion
```

1. **Voice to text**: OpenAI Whisper running on your Mac (`spasht/asr.py`), or the **Wispr Flow** API
   (`spasht/asr_wispr.py`) with automatic fallback to Whisper.
2. **Accent**: 6 instant studio accents from macOS voices, plus 27 accents copied from real speakers with
   Chatterbox text-to-speech (`spasht/tts.py`, `spasht/accents.py`).
3. **Your voice**: Chatterbox voice conversion swaps the stock voice for yours (`spasht/voice_clone.py`).

Everything runs on your Mac unless you switch voice-to-text to Wispr Flow.

## Accents

| Type | Accents | Speed |
|---|---|---|
| Quick (macOS voices) | American, British, Irish, Australian, South African, Indian | about as long as your recording |
| Real-speaker (Chatterbox) | Scottish, Nigerian, Kenyan, Ghanaian, Jamaican, Arabic (Egypt), Hebrew, Spanish, Catalan, French, German, Dutch, Italian, Romanian, Bulgarian, Lithuanian, Latin American Spanish, Brazilian Portuguese, Chinese, Japanese, Vietnamese, Indonesian, and more (27) | several minutes for a 30 s recording |

Accent clips in `accents/` come from the EDACC corpus (CC BY-SA 4.0); see `accents/README.md`.

## Run it

Requires macOS on Apple Silicon and Python 3.10.

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Open http://localhost:7860, record, tick accents, press **Convert my voice**.
The first run downloads the speech models (about 5 GB) from Hugging Face.

## Using Wispr Flow for voice-to-text (optional)

1. Get API access from Wispr (enterprise@wisprflow.ai), then create a key at https://platform.wisprflow.ai.
2. `cp .env.example .env` and paste your key into `WISPR_API_KEY`. (`.env` is git-ignored.)
3. Restart the app. The label under the title reads **Voice-to-text: Wispr Flow**.

If Wispr fails (bad key, no network, over 6 minutes, server error, daily cap), that recording uses local Whisper and
the status line says why. `WISPR_DAILY_MINUTES` (default 60) caps paid usage.

## Project layout

| Path | What it is |
|---|---|
| `app.py`, `ui/style.css` | the web app (Gradio) |
| `spasht/pipeline.py` | `convert_many`: transcribe once, then each accent |
| `spasht/asr.py`, `spasht/asr_wispr.py` | voice-to-text: Whisper, Wispr Flow, fallback |
| `spasht/accents.py`, `spasht/tts.py` | accent catalog and speech engines |
| `spasht/voice_clone.py` | voice conversion and voice-match score |
| `spasht/cli.py` | command line, with glossary and a check that names and numbers survive |
| `eval/` | Whisper and accent benchmarks, dataset fetchers |
| `tests/` | `pytest` suite (36 tests, incl. a mock Wispr server) |

## Benchmarks

Whisper on 80 real Indian-English clips (EDACC, 3 speakers), word error rate:
`base.en` 9.5% · `small.en` 8.2% (default) · `large-v3-turbo` 6.1%.

```bash
.venv/bin/python -m eval.fetch_edacc            # download the real-voice test clips
.venv/bin/python -m eval.asr_eval small.en large-v3-turbo --set edacc
.venv/bin/python -m eval.asr_eval wispr --set edacc   # needs WISPR_API_KEY
.venv/bin/python -m pytest -q tests
```

## Limits

- File-based: record, then convert. Live conversion during calls is not built yet.
- Real-speaker accents are slow on a Mac.
- No built-in Saudi or Canadian accent (the source corpus has none).
- Accuracy numbers come from a small set of speakers.

## Roadmap

1. Live, chunked conversion during calls
2. Virtual microphone for Zoom, Meet and Teams
3. Wispr Flow streaming (WebSocket) for lower latency
