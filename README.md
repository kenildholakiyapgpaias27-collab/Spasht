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
                  Whisper (local)    Piper / Chatterbox           Chatterbox voice
                  or Wispr Flow API  copying a real speaker       conversion
```

1. **Voice to text**: OpenAI Whisper running on your computer (`spasht/asr.py`), or the **Wispr Flow** API
   (`spasht/asr_wispr.py`) with automatic fallback to Whisper.
2. **Accent**: 6 quick accents from Piper voices, which work the same on every OS, plus 27 accents copied from
   real speakers with Chatterbox text-to-speech (`spasht/tts.py`, `spasht/accents.py`).
3. **Your voice**: Chatterbox voice conversion swaps the stock voice for yours (`spasht/voice_clone.py`).
4. **Your timing**: each phrase is said when you said it, at a pace that fits, and your pauses stay, so a
   30-second recording comes back as 30 seconds (`spasht/timing.py`). On 9 recordings of 24–70 s, every result
   matched the recording's length exactly. The voice's pace changes by at most 0.6–1.6x, then the audio by
   0.75–1.35x. If you speak more slowly than that allows, a phrase ends with a short silence instead of being
   stretched until it's hard to follow. `python -m spasht.cli --pace 175` speaks at a fixed pace instead.

Everything runs on your computer unless you switch voice-to-text to Wispr Flow.

## Accents

| Type | Accents | Speed |
|---|---|---|
| Quick (Piper voices) | American, British, Irish, Australian, South African, Indian | fastest |
| Real-speaker (Chatterbox) | Scottish, Nigerian, Kenyan, Ghanaian, Jamaican, Arabic (Egypt), Hebrew, Spanish, Catalan, French, German, Dutch, Italian, Romanian, Bulgarian, Lithuanian, Latin American Spanish, Brazilian Portuguese, Chinese, Japanese, Vietnamese, Indonesian, and more (27) | slower; the first use downloads about 3 GB |

Accent clips in `accents/` come from the EDACC corpus (CC BY-SA 4.0); see `accents/README.md`.
The quick voices were trained on VCTK (CC BY 4.0), Hi-Fi TTS (CC BY 4.0) and LibriVox (public domain) recordings.
`piper-tts` is licensed under GPL-3.0; check its terms before you distribute Spasht with it.

## Run it

| System | Supported |
|---|---|
| Windows 10/11 (Intel or AMD) | yes; uses an NVIDIA GPU if there is one |
| Ubuntu 22.04 / 24.04 and similar Linux | yes; uses an NVIDIA GPU if there is one |
| macOS on Apple silicon | yes; uses the Apple GPU |
| Intel Macs, Windows on ARM | no: PyTorch 2.6 isn't available for them |

You need Python 3.10, 3.11 or 3.12. One command sets everything up the first time, then starts the app:

| System | Command |
|---|---|
| Windows | `py -3.12 run.py` |
| macOS | `python3.12 run.py` |
| Ubuntu | `sudo apt install python3-venv` (once), then `python3 run.py` |

Open http://localhost:7860, record, tick accents, press **Convert my voice**.
The first run downloads a few GB of packages (into `~/.spasht/venv`; change it with `SPASHT_VENV`) and about 2 GB
of speech models.

| Setting (environment variable or `.env`) | Meaning |
|---|---|
| `SPASHT_DEVICE` | `auto` (default), `cuda`, `mps` or `cpu` |
| `SPASHT_QUICK_ENGINE` | `piper` (default), or `say` for the built-in voices on macOS |
| `SPASHT_KEEP_MINUTES` | delete recordings and results after this long (default 30) |

## Live in Google Meet (phrase mode)

Spasht can re-speak you live into a **virtual microphone** that Google Meet, Zoom or Teams uses as its mic. It
changes how *you* sound to other people, not how they sound to you.

It can't be instant: Spasht has to hear some words before it can say them in another accent. It listens, converts
and plays at the same time. It converts each phrase at a short pause, or after 4 s of nonstop speech
(`SPASHT_LIVE_MAX_PHRASE`). If playback falls behind, it speaks up to 25% faster. If conversion falls too far
behind, it skips the oldest phrases and shows how many.

Seconds from saying a word to listeners hearing it, in the British accent, measured on Windows with an RTX 3050 Ti
(4 GB). These come from four recordings of two Indian speakers, played in real time through Spasht without Google
Meet, a microphone or a virtual cable, which add their own delay:

| Voice | Middle word | Worst word | Before this version, worst | Words lost |
|---|---|---|---|---|
| Stock voice | 3.7–4.7 s | 5.1 s | 15.4 s | 2.5% |
| Your own voice | 3.9–5.1 s | 5.6 s | 16.3 s | 3.9% |

"Words lost" counts words that didn't come through correctly; it was 0.7% (stock) and 1.4% (own voice) before this
version. Expect more delay without an NVIDIA GPU, or on a laptop running on battery. The new version hasn't been
timed on a Mac. Measure your own computer with `python -m eval.live_eval me.wav --own-voice`.

1. Install a virtual microphone: **VB-Cable** (Windows), **BlackHole 2ch** (macOS), or a PipeWire/PulseAudio null
   sink (Linux). On Windows, restart the computer afterwards.
2. In Spasht, open **4 · Live in Google Meet** and press **Refresh**. Pick the virtual microphone under **Send my
   voice to** (with VB-Cable: **CABLE Input**) and an accent.
3. In Google Meet, open **Settings → Audio → Microphone** and pick the other end of it (with VB-Cable: **CABLE
   Output**; with BlackHole, the same device). Keep **Speakers** set to your headphones, not the cable.
4. Press **Sound check** and watch Meet's microphone level move. Then press **Start live**, and wear headphones.

Spasht never listens to a virtual cable, even if Windows makes it the default microphone, because it would hear its
own voice in a loop. You can also run it from a terminal: `python -m spasht.live --list-devices`, then
`python -m spasht.live --output "CABLE Input" --accent uk`.

Live mode uses the microphone of the computer running Spasht, so it only appears when Spasht runs locally.
Real-speaker accents are too slow for live use.

## Install it as an app (PWA)

Open Spasht in Chrome or Edge and choose **Install app** on the page or in the address bar. In Safari on a Mac,
use **File > Add to Dock**. Spasht still has to be running on your computer to convert a voice; if it isn't, the
app shows a page saying so. Only static files are saved for offline use, never recordings or results.

## Opening Spasht to other devices

By default only your own computer can open Spasht. Phones and other computers need HTTPS, which browsers also
require for the microphone and for installing the app. Spasht won't start on a network without these settings:

```
SPASHT_HOST=0.0.0.0
SPASHT_ALLOWED_HOSTS=spasht.example.com
SPASHT_USERNAME=you
SPASHT_PASSWORD=at-least-12-characters
SPASHT_SSL_CERT=/path/to/cert.pem
SPASHT_SSL_KEY=/path/to/key.pem
```

If a proxy provides HTTPS, keep the default `SPASHT_HOST`, set `SPASHT_BEHIND_PROXY=1` instead of the two
certificate settings, and make sure only the proxy can reach Spasht's port.

## Deploy on Vercel

Vercel can't run the speech models: it has no GPU, functions are capped at about 250 MB (PyTorch alone is bigger), and requests time out. So the work is split in two:

- **Front end on Vercel:** the static page in `web/`. It records in the browser and shows the results.
- **Backend anywhere that runs Docker:** the full app, with its JSON API (`/api/convert`) at the same address. A free Hugging Face Space is the easiest choice.

**1. Backend on a Hugging Face Space**
1. On huggingface.co: **New Space** → SDK **Docker** → **Blank**. Name it `spasht`.
2. Upload this project's files to the Space, using **Files → Add file → Upload files** or `git push`. Don't upload `.env`, `outputs/`, `profile/` or `samples/`, and **keep the Space's own `README.md`**: its header (`sdk: docker`, add `app_port: 7860`) is the Space's settings, so don't replace it with this one. Hugging Face builds from the `Dockerfile`.
3. Add the Space's **Settings → Variables and secrets** listed below.
4. Wait for the build to finish. The first start downloads the models, which takes a few minutes.

Secrets for step 3:

| Name | Value |
|---|---|
| `SPASHT_ALLOWED_HOSTS` | the Space's own address, e.g. `yourname-spasht.hf.space` |
| `SPASHT_CORS_ORIGINS` | your Vercel address, e.g. `https://spasht.vercel.app` (comma-separate several) |
| `SPASHT_USERNAME`, `SPASHT_PASSWORD` | the login for the Space's own Gradio page (password 12+ characters) |

The free Space hardware is CPU only. Quick accents take seconds, but converting into your own voice is much slower than on a Mac. For speed, pick a GPU in **Settings → Space hardware** (paid) and change `ARG TORCH=cpu` to `ARG TORCH=cu124` in the `Dockerfile`. The same `Dockerfile` also runs on Render, Railway or Fly.io.

**2. Front end on Vercel**
1. On vercel.com: **Add New → Project** → import this GitHub repo. Leave the settings as they are: `vercel.json` already says to serve only `web/`.
2. Under **Environment Variables**, add `SPASHT_API_URL` = your backend address, e.g. `https://yourname-spasht.hf.space`.
3. Click **Deploy**. If you later change the Vercel address, update `SPASHT_CORS_ORIGINS` on the backend to match.

To try both halves on your own computer:

```bash
SPASHT_CORS_ORIGINS=http://localhost:5173 python app.py
```

```bash
python -m http.server 5173 --directory web
```

Then open http://localhost:5173.

Notes:
- The API answers only the sites listed in `SPASHT_CORS_ORIGINS`. Browsers enforce this; scripts outside a browser can ignore it. The API has a rate limit, but treat it as a public demo.
- A free Space sleeps when nobody uses it. The page shows "Waking up" and retries for up to 4 minutes.
- Live mode (Google Meet) also works on the Vercel page, in **Chrome or Edge** on macOS, Windows and Ubuntu, in two directions:
  - **Others hear you in an accent:** the page listens to your microphone, sends each phrase to `/api/live`, and plays the reply into a virtual microphone that you pick in Meet: BlackHole (macOS), VB-Cable (Windows) or a PipeWire/PulseAudio null sink (Ubuntu; the page shows the two `pactl` lines).
  - **You hear the meeting in an accent:** share the Meet tab with its audio, and the page plays what others say in the chosen accent in your headphones. Nothing to install.
- `serve-public.sh` runs the backend on your own computer behind a free Cloudflare quick tunnel, so the Vercel page can use it without a Hugging Face Space. The tunnel address changes each start: update `SPASHT_API_URL` in Vercel.

## Using Wispr Flow for voice-to-text (optional)

1. Get API access from Wispr (enterprise@wisprflow.ai), then create a key at https://platform.wisprflow.ai.
2. `cp .env.example .env` and paste your key into `WISPR_API_KEY`. (`.env` is git-ignored.)
3. Restart the app. The label under the title reads **Voice-to-text: Wispr Flow**.

If Wispr fails (bad key, no network, over 6 minutes, server error, daily cap), that recording uses local Whisper and
the status line says why. `WISPR_DAILY_MINUTES` (default 60) caps paid usage.

## Project layout

| Path | What it is |
|---|---|
| `run.py` | sets up and starts Spasht on any supported system |
| `app.py`, `ui/style.css` | the web app (Gradio) |
| `ui/pwa/`, `spasht/server.py` | installable app files and the web server |
| `spasht/security.py` | host, origin, size and rate checks; security headers |
| `spasht/audio.py`, `spasht/workspace.py` | recording checks; temporary files and their removal |
| `spasht/models.py` | model downloads, fixed to known versions |
| `spasht/pipeline.py` | `convert_many`: transcribe once, then each accent |
| `spasht/asr.py`, `spasht/asr_wispr.py` | voice-to-text: Whisper, Wispr Flow, fallback |
| `spasht/accents.py`, `spasht/tts.py` | accent catalog and speech engines |
| `spasht/voice_clone.py` | voice conversion and voice-match score |
| `spasht/api.py` | JSON API for the Vercel front end (`/api/accents`, `/api/convert`) |
| `web/`, `vercel.json` | the static front end deployed on Vercel |
| `Dockerfile` | the backend as a container (Hugging Face Space, Render, Railway, Fly.io) |
| `spasht/cli.py` | command line, with glossary and a check that names and numbers survive |
| `eval/` | Whisper and accent benchmarks, dataset fetchers |
| `tests/` | `pytest` suite; CI runs it on Ubuntu, Windows and macOS, including real quick-accent speech |

## Benchmarks

Whisper on 80 real Indian-English clips (EDACC, 3 speakers), word error rate:
`base.en` 9.5% · `small.en` 8.2% · `large-v3-turbo` 6.1%. Spasht uses `large-v3-turbo` when Whisper runs on an
NVIDIA GPU (automatic on Windows) and `small.en` otherwise; set `SPASHT_WHISPER_MODEL` to choose.

Run these with the environment's Python: `~/.spasht/venv/bin/python`, or
`%USERPROFILE%\.spasht\venv\Scripts\python.exe` on Windows.

```bash
python -m eval.fetch_edacc            # download the real-voice test clips
python -m eval.asr_eval small.en large-v3-turbo --set edacc
python -m eval.asr_eval wispr --set edacc   # needs WISPR_API_KEY
python -m pytest -q tests
```

## Limits

- File-based: record, then convert. Live conversion during calls is not built yet.
- Real-speaker accents are slow, especially without a GPU.
- No built-in Saudi or Canadian accent (the source corpus has none).
- Accuracy numbers come from a small set of speakers.

## Roadmap

1. Live, chunked conversion during calls
2. Virtual microphone for Zoom, Meet and Teams
3. Wispr Flow streaming (WebSocket) for lower latency
