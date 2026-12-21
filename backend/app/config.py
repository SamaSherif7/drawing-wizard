from pathlib import Path
import os
from dotenv import load_dotenv
BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")
CHECKPOINT_DIR = BASE_DIR / "models" / "checkpoints"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
DEVICE = os.getenv("TORCH_DEVICE", "cuda" if __import__("torch").cuda.is_available() else "cpu")
IMAGE_SIZE = 128
MAX_RETRIES = int(os.getenv("MAX_MODEL_ATTEMPTS", "3"))
