# Shorts Factory

[![Lint](https://github.com/prasannabiswas-iitb/shorts-factory/actions/workflows/lint.yml/badge.svg)](https://github.com/prasannabiswas-iitb/shorts-factory/actions/workflows/lint.yml)

An end-to-end Python pipeline for automating vertical short-form science and history videos (YouTube Shorts / Instagram Reels) by orchestrating text, search-grounding, speech, image, and video generation APIs alongside programmatic video assembly.

## Pipeline Overview

```text
01_generate_topics.py  ──▶  data/topics.json
        │
        ▼
02_generate_scripts.py ──▶  Google Search grounding + Pydantic schema
        │                   ──▶ data/scripts/day_XX.json
        ▼
03_generate_assets.py  ──▶  TTS (.wav) + Nano Banana keyframes (.png)
        │                   + Hybrid Omni video / local Ken Burns (.mp4)
        ▼
04_assemble_video.py   ──▶  Audio-synced 1080x1920 Short + safe-zone captions
                            ──▶ data/final/day_XX_final.mp4
                            ──▶ data/final/day_XX_description.txt
```

## Key Engineering Highlights

- **Search-Grounded Scripts & Citations:** Uses Google Search grounding to pull verifiable facts and source URLs before formatting into a strict 10-scene Pydantic JSON schema (`what_we_simplified` transparency note + ready-to-paste YouTube description).
- **10 Rotating Hook Formats:** Automatically cycles across storytelling structures (`Constraint-Cascade`, `Impossible Paradox`, `Scale Shock`, `Myth-Buster`, `Reverse Timeline`, and more).
- **Hybrid Video Cost Control:** Animates only high-impact beats (Scenes `1`, `2`, `5`, and `10`) via the video generation API (`VIDEO_SCENE_SPECS`), while rendering free, smoothstep-eased, subpixel-interpolated Ken Burns motion locally for the remaining scenes.
- **Graceful Filter Fallback:** Sanitizes real-person names out of motion prompts, retries with a camera-only instruction if content moderation blocks a clip, and falls back to local `1080x1920` Ken Burns rendering without masking real auth or quota errors.
- **Stroke-Aware Safe-Zone Captions:** Measures wrapped text bounding boxes *including* stroke width to prevent edge clipping, and anchors captions above the bottom ~32% Shorts/Reels UI overlay zone.

## Setup

### 1. Install FFmpeg
- **Windows (PowerShell):** `winget install Gyan.FFmpeg`
- **macOS:** `brew install ffmpeg`
- **Ubuntu / Debian:** `sudo apt install ffmpeg`

### 2. Create a Virtual Environment & Install Dependencies
```bash
uv venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

uv pip install -r requirements.txt
```
*(Standard `python -m venv .venv` and `pip install -r requirements.txt` also work.)*

### 3. Configure Environment Variables
```bash
cp .env.example .env
```
Add your Google AI Studio key to `.env`:
```env
GEMINI_API_KEY=your_api_key_here
```
Model IDs (`TEXT_MODEL`, `IMAGE_MODEL`, `VIDEO_MODEL`, `TTS_MODEL`, `TTS_VOICE`) can also be overridden in `.env` without editing `config.py`.

## Usage

A sample script is included at `data/scripts/day_01.json` so you can test asset generation and assembly right away, or run the full pipeline from scratch:

```bash
# 1. Generate a topic calendar (default: 30 days; pass any integer e.g. 60)
python 01_generate_topics.py 30

# 2. Research and generate grounded 10-scene JSON scripts (resume-safe; optional day argument)
python 02_generate_scripts.py
# Or generate a single day:
python 02_generate_scripts.py 1

# 3. Generate TTS audio, keyframes, and scene video clips for Day 1
python 03_generate_assets.py 1

# 4. Assemble the final 1080x1920 Short with synced captions and description file
python 04_assemble_video.py 1
```

Outputs are saved to:
- `data/final/day_01_final.mp4`
- `data/final/day_01_description.txt`

## Project Structure

```text
shorts_factory/
├── .github/
│   └── workflows/
│       └── lint.yml         # GitHub Actions CI: Ruff lint, compile & JSON checks
├── 01_generate_topics.py    # Generates a multi-day topic calendar
├── 02_generate_scripts.py   # Grounded research + structured 10-scene script JSONs
├── 03_generate_assets.py    # TTS, keyframes, Omni animation, and Ken Burns fallback
├── 04_assemble_video.py     # Final 9:16 video assembly with safe-zone captions
├── config.py                # Env loading, Gemini client, model IDs, style prefix
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
├── .gitignore               # Excludes secrets, venvs, and heavy media outputs
├── LICENSE                  # MIT License
└── data/
    └── scripts/
        └── day_01.json      # Ready-to-run sample script (Black Holes)
```

## License

MIT License — see [LICENSE](LICENSE).
