"""Central settings. Override any of these with environment variables."""
import os
import platform
from pathlib import Path

# Whisper speech-to-text. Pick from eval results: `python -m eval.asr_eval <models...>`
WHISPER_MODEL = os.getenv("SPASHT_WHISPER_MODEL", "small.en")
_APPLE = platform.system() == "Darwin" and platform.machine() == "arm64"
WHISPER_DEVICE = os.getenv("SPASHT_WHISPER_DEVICE", "mps" if _APPLE else "cpu")   # mps ≈ 1.7x faster than cpu on Apple Silicon
WHISPER_COMPUTE = os.getenv("SPASHT_WHISPER_COMPUTE", "float16" if _APPLE else "int8")
WHISPER_BEAM = int(os.getenv("SPASHT_WHISPER_BEAM", "5"))

PROFILE_PATH = Path(os.getenv("SPASHT_PROFILE", "profile/voice.wav"))

# Speech-to-text engine: "whisper" (local, default) or "wispr" (Wispr Flow cloud API, needs WISPR_API_KEY).
# With "wispr", any Wispr failure falls back to local Whisper so a conversion never fails.
ASR_ENGINE = os.getenv("SPASHT_ASR", "whisper").strip().lower()
WISPR_BASE_URL = os.getenv("WISPR_BASE_URL", "https://platform-api.wisprflow.ai/api/v1/dash").rstrip("/")
WISPR_TIMEOUT = float(os.getenv("WISPR_TIMEOUT", "60"))
WISPR_DAILY_MINUTES = float(os.getenv("WISPR_DAILY_MINUTES", "60"))  # 0 = no cap; Wispr's dashboard has none
WISPR_USAGE_FILE = Path(os.getenv("WISPR_USAGE_FILE", str(Path.home() / ".spasht" / "wispr_usage.json")))
