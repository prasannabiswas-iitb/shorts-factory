import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found. Copy .env.example to .env and add your key.")

client = genai.Client(
    api_key=api_key,
    http_options={"api_version": "v1beta"},
)

# Model IDs (overridable via .env)
TEXT_MODEL = os.getenv("TEXT_MODEL", "gemini-3.8-flash")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-nano-banana-3")
VIDEO_MODEL = os.getenv("VIDEO_MODEL", "gemini-omni-1.2-flash")  # Interactions API (3s-15s, 9:16)
TTS_MODEL = os.getenv("TTS_MODEL", "gemini-3.8-flash-tts")
TTS_VOICE = os.getenv("TTS_VOICE", "Charon")                     # Calm, dry documentary tone

# Consistent channel-wide aesthetic prepended to every keyframe prompt
STYLE_PREFIX = (
    "Clean 3D scientific cutaway illustration on a matte dark slate background, "
    "crisp rim lighting, minimal studio documentary aesthetic, high contrast, "
    "no text, no watermarks, 9:16 vertical composition. "
)

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
TOPICS_FILE = DATA_DIR / "topics.json"
