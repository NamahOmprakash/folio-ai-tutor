"""All settings in one place. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Models. Defaults are free, local Ollama models. CHAT_BASE_URL can be any
# OpenAI-compatible endpoint, so a hosted chat model is a settings change only.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", OLLAMA_URL + "/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
CHAT_API_KEY = os.getenv("CHAT_API_KEY", "ollama")

# Retrieval. The thresholds come from scripts/calibrate.py (see README).
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.60"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.67"))

MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
IMAGES_JSON = ROOT / "data" / "images.json"
IMAGES_DIR = ROOT / "static" / "images"
IMG_TOPIC_SIM = float(os.getenv("IMG_TOPIC_SIM", "0.60"))
