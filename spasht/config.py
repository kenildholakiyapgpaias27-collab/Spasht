"""Central settings. Override any of these with environment variables."""
import os
import platform
from pathlib import Path

# Whisper speech-to-text. Pick from eval results: `python -m eval.asr_eval <models...>`
# "auto" is large-v3-turbo on an NVIDIA GPU (on 80 Indian-English clips: 6.0% of words wrong, against 8.1% for
# small.en, at nearly the same speed there), and small.en everywhere else, where the larger model would be slow.
WHISPER_MODEL = os.getenv("SPASHT_WHISPER_MODEL", "auto").strip()
_APPLE = platform.system() == "Darwin" and platform.machine() == "arm64"
# auto | cuda | mps | cpu. mps is about 1.7x faster than cpu on Apple silicon. "auto" uses an NVIDIA GPU on Windows,
# where it was measured at about 5x faster than cpu. On Linux, set "cuda" yourself: if the NVIDIA libraries aren't
# found there, Whisper's engine can stop the whole program instead of raising an error we could handle.
WHISPER_DEVICE = os.getenv("SPASHT_WHISPER_DEVICE", "mps" if _APPLE else "auto").strip().lower()
WHISPER_COMPUTE = os.getenv("SPASHT_WHISPER_COMPUTE", "float16" if _APPLE else "auto").strip().lower()
WHISPER_BEAM = int(os.getenv("SPASHT_WHISPER_BEAM", "5"))

# Where the voice models run: auto | cuda (NVIDIA) | mps (Apple) | cpu
DEVICE = os.getenv("SPASHT_DEVICE", "auto").strip().lower()
# Voice-conversion decoder: fast (trained to need only 2 single steps) | standard (10 steps, each done twice)
VC_DECODER = os.getenv("SPASHT_VC_DECODER", "fast").strip().lower()
# Refinement steps; 0 means the decoder's own default (standard 10, fast 2).
VC_STEPS = int(os.getenv("SPASHT_VC_STEPS", "0"))
# Seconds of the recording the decoder continues from (up to 10). More matches the voice slightly better but
# takes longer. On 120 British and American clips (2 speakers), the accent classifier agreed with:
#   standard, 10 steps, 10 s: 100 | standard, 10 steps, 3 s: 104 | fast, 2 steps, 3 s: 107 | before conversion: 109
# Those ranges overlap, so this shows the fast settings don't clearly hurt the accent, not that they improve it.
# Voice match was 0.887, 0.885 and 0.876. Compare settings yourself with eval/conversion_eval.py.
# The voice fingerprint always uses up to 10 s, whatever this is.
VC_EXAMPLE_SECONDS = float(os.getenv("SPASHT_VC_EXAMPLE_SECONDS", "3"))
# Live mode (Google Meet). Steps: 2 suits the fast decoder; with the standard one, 4 kept the voice match at
# ~77% vs ~79% for 10 and ran about 3x faster on a Mac.
LIVE_VC_STEPS = int(os.getenv("SPASHT_LIVE_VC_STEPS", "2" if VC_DECODER == "fast" else "4"))
# Whisper in live mode: model and beam size. Speed matters more here than in normal conversions.
LIVE_WHISPER_MODEL = os.getenv("SPASHT_LIVE_WHISPER_MODEL", WHISPER_MODEL).strip()
# Longest stretch of nonstop speech converted at once, in seconds. With 4 recordings in the user's own voice,
# 4 s had a shorter worst delay than 6 s (5.8 s against 6.6 s) and lost no more words (2.9% against 3.9%).
LIVE_MAX_PHRASE = float(os.getenv("SPASHT_LIVE_MAX_PHRASE", "4"))
LIVE_WHISPER_BEAM = int(os.getenv("SPASHT_LIVE_WHISPER_BEAM", "5"))
# Quick accents: piper (same voices on Windows, macOS and Linux) | say (built-in voices, macOS only)
QUICK_ENGINE = os.getenv("SPASHT_QUICK_ENGINE", "piper").strip().lower()
# Temporary recordings and results are deleted after this many minutes.
KEEP_MINUTES = float(os.getenv("SPASHT_KEEP_MINUTES", "30"))
# Longest recording accepted, and the largest upload.
MAX_SECONDS = float(os.getenv("SPASHT_MAX_SECONDS", "180"))
MAX_UPLOAD_MB = int(os.getenv("SPASHT_MAX_UPLOAD_MB", "40"))

PROFILE_PATH = Path(os.getenv("SPASHT_PROFILE", "profile/voice.wav"))

# Speech-to-text engine: "whisper" (local, default) or "wispr" (Wispr Flow cloud API, needs WISPR_API_KEY).
# With "wispr", any Wispr failure falls back to local Whisper so a conversion never fails.
ASR_ENGINE = os.getenv("SPASHT_ASR", "whisper").strip().lower()
WISPR_BASE_URL = os.getenv("WISPR_BASE_URL", "https://platform-api.wisprflow.ai/api/v1/dash").rstrip("/")
WISPR_TIMEOUT = float(os.getenv("WISPR_TIMEOUT", "60"))
WISPR_DAILY_MINUTES = float(os.getenv("WISPR_DAILY_MINUTES", "60"))  # 0 = no cap; Wispr's dashboard has none
WISPR_USAGE_FILE = Path(os.getenv("WISPR_USAGE_FILE", str(Path.home() / ".spasht" / "wispr_usage.json")))
