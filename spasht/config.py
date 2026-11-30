"""Central settings. Override any of these with environment variables."""
import os
import platform
from pathlib import Path

# Whisper speech-to-text. Pick from eval results: `python -m eval.asr_eval <models...>`
WHISPER_MODEL = os.getenv("SPASHT_WHISPER_MODEL", "small.en")
_APPLE = platform.system() == "Darwin" and platform.machine() == "arm64"
# auto | cuda | mps | cpu. mps is about 1.7x faster than cpu on Apple silicon. "auto" uses an NVIDIA GPU on Windows,
# where it was measured at about 5x faster than cpu. On Linux, set "cuda" yourself: if the NVIDIA libraries aren't
# found there, Whisper's engine can stop the whole program instead of raising an error we could handle.
WHISPER_DEVICE = os.getenv("SPASHT_WHISPER_DEVICE", "mps" if _APPLE else "auto").strip().lower()
WHISPER_COMPUTE = os.getenv("SPASHT_WHISPER_COMPUTE", "float16" if _APPLE else "auto").strip().lower()
WHISPER_BEAM = int(os.getenv("SPASHT_WHISPER_BEAM", "5"))

# Where the voice models run: auto | cuda (NVIDIA) | mps (Apple) | cpu
DEVICE = os.getenv("SPASHT_DEVICE", "auto").strip().lower()
# Refinement steps in voice conversion (10 is the model default). Fewer is faster but may sound worse.
VC_STEPS = int(os.getenv("SPASHT_VC_STEPS", "10"))
# Live mode (Google Meet): 4 steps keep the voice match at ~77% vs ~79% and run about 3x faster on a Mac.
LIVE_VC_STEPS = int(os.getenv("SPASHT_LIVE_VC_STEPS", "4"))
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
