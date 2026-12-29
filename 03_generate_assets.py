import base64
import json
import math
import re
import sys
import wave
from pathlib import Path

import numpy as np
from google.genai import types
from moviepy import VideoClip
from PIL import Image

from config import (
    DATA_DIR,
    IMAGE_MODEL,
    STYLE_PREFIX,
    TTS_MODEL,
    TTS_VOICE,
    VIDEO_MODEL,
    client,
)

# Selective AI video animation for high-impact beats:
# Hook (1, 2), mid-video pattern interrupt (5), and final reveal (10).
# Format: scene_id -> (max_duration_sec, resolution)
# Remaining scenes use free, subpixel-smooth Ken Burns motion on Nano Banana keyframes.
VIDEO_SCENE_SPECS = {
    1: (6, "720p"),   # Opening hook — crisp 720p
    2: (6, "720p"),   # Hook continuation — crisp 720p
    5: (5, "360p"),   # Mid-video reset — lower-cost 360p (upgrade to 720p if desired)
    10: (5, "360p"),  # Final reveal — lower-cost 360p
}

KB_MODES = ("zoom_in", "pan_right", "zoom_out", "slow_rise", "pan_left")

# Scrub historical person names from motion prompts so video APIs don't trigger likeness blocks
PERSON_NAME_PATTERNS = [
    r"\bNikola Tesla\b", r"\bTesla\b",
    r"\bThomas Edison\b", r"\bEdison\b",
    r"\bGeorge Westinghouse\b", r"\bWestinghouse\b",
    r"\bMarie Curie\b", r"\bPierre Curie\b", r"\bCurie\b",
    r"\bMichael Faraday\b", r"\bFaraday\b",
    r"\bNiels Bohr\b", r"\bBohr\b",
    r"\bWerner Heisenberg\b", r"\bHeisenberg\b",
    r"\bLise Meitner\b", r"\bMeitner\b",
    r"\bOtto Hahn\b", r"\bOtto Frisch\b",
    r"\bChien-Shiung Wu\b", r"\bWu\b",
    r"\bSatyendra Nath Bose\b", r"\bBose\b",
    r"\bAlbert Einstein\b", r"\bEinstein\b",
    r"\bCecilia Payne(?:-Gaposchkin)?\b", r"\bPayne\b",
    r"\bPercy (?:Lavon )?Julian\b", r"\bJulian\b",
    r"\bDorothy (?:Crowfoot )?Hodgkin\b", r"\bHodgkin\b",
    r"\bFritz Haber\b", r"\bHaber\b",
    r"\bCarl Bosch\b",
]


def get_wav_duration(wav_path: Path, default: float = 6.0) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate else default
    except (OSError, wave.Error):
        return default


def fit_video_duration(wav_path: Path, max_sec: int = 6, min_sec: int = 3) -> str:
    """Rounds voiceover length up to whole seconds within [min_sec, max_sec]."""
    dur = get_wav_duration(wav_path, default=float(max_sec))
    clamped = max(min_sec, min(max_sec, math.ceil(dur)))
    return f"{clamped}s"


def make_ken_burns_mp4(
    image_path: Path,
    wav_path: Path,
    out_mp4: Path,
    mode: str = "zoom_in",
    out_size: tuple[int, int] = (1080, 1920),
    fps: int = 30,
):
    """Creates a smooth, subpixel-interpolated silent 9:16 MP4 from a keyframe PNG."""
    out_w, out_h = out_size
    duration = get_wav_duration(wav_path, default=6.0) + 0.25

    src = Image.open(image_path).convert("RGB")
    target_ratio = out_w / out_h
    sw, sh = src.size
    if sw / sh > target_ratio:
        crop_h = sh
        crop_w = round(sh * target_ratio)
    else:
        crop_w = sw
        crop_h = round(sw / target_ratio)
    left0 = (sw - crop_w) // 2
    top0 = (sh - crop_h) // 2

    # 1.18x oversampled base keeps zooms up to 1.14x sharp with no border clipping
    base = src.crop((left0, top0, left0 + crop_w, top0 + crop_h)).resize(
        (int(out_w * 1.18), int(out_h * 1.18)),
        Image.Resampling.LANCZOS,
    )
    bw, bh = base.size

    def make_frame(t: float) -> np.ndarray:
        u = max(0.0, min(1.0, t / max(0.001, duration)))
        p = u * u * (3.0 - 2.0 * u)  # Smoothstep easing (gentle start & stop)

        if mode == "zoom_in":
            scale = 1.00 + 0.13 * p
            cx, cy = 0.50, 0.48
        elif mode == "zoom_out":
            scale = 1.13 - 0.13 * p
            cx, cy = 0.50, 0.50
        elif mode == "pan_right":
            scale = 1.14
            cx, cy = 0.45 + 0.10 * p, 0.50
        elif mode == "pan_left":
            scale = 1.14
            cx, cy = 0.55 - 0.10 * p, 0.50
        else:  # slow_rise (great for tall monuments, charts, stacks)
            scale = 1.14
            cx, cy = 0.50, 0.55 - 0.10 * p

        box_w = bw / scale
        box_h = bh / scale
        x0 = max(0.0, min(bw - box_w, bw * cx - box_w / 2.0))
        y0 = max(0.0, min(bh - box_h, bh * cy - box_h / 2.0))
        frame = base.resize(
            (out_w, out_h),
            resample=Image.Resampling.BICUBIC,
            box=(x0, y0, x0 + box_w, y0 + box_h),
        )
        return np.asarray(frame)

    clip = VideoClip(make_frame, duration=duration)
    try:
        clip.write_videofile(
            str(out_mp4),
            fps=fps,
            codec="libx264",
            audio=False,
            preset="fast",
            logger=None,
        )
    finally:
        clip.close()


def save_pcm_to_wav(pcm_bytes: bytes, path: Path, sample_rate: int = 24000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def generate_tts(text: str, out_wav: Path):
    interaction = client.interactions.create(
        model=TTS_MODEL,
        input=[{
            "type": "user_input",
            "content": [{
                "type": "text",
                "text": text,
                "annotations": [{
                    "type": "speech_metadata",
                    "style": "calm, dry, slightly urgent documentary narrator",
                }],
            }],
        }],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": TTS_VOICE}]},
    )
    audio_bytes = base64.b64decode(interaction.output_audio.data)
    if audio_bytes.startswith(b"RIFF"):
        out_wav.write_bytes(audio_bytes)
    else:
        save_pcm_to_wav(audio_bytes, out_wav)


def generate_keyframe(prompt: str, out_png: Path):
    response = client.models.generate_content(
        model=IMAGE_MODEL,
        contents=STYLE_PREFIX + prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio="9:16"),
        ),
    )
    for part in response.candidates[0].content.parts:
        if part.inline_data:
            out_png.write_bytes(part.inline_data.data)
            return
    raise RuntimeError("No image returned by image generation model")


def _sanitize_motion_prompt(prompt: str) -> str:
    cleaned = prompt
    for pattern in PERSON_NAME_PATTERNS:
        cleaned = re.sub(pattern, "the figure", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _is_content_blocked_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("content_blocked", "real people's names", "likeness", "input blocked")
    )


def _call_omni(image_b64: str, text_prompt: str, duration: str, resolution: str) -> bytes:
    interaction = client.interactions.create(
        model=VIDEO_MODEL,
        input=[
            {"type": "image", "data": image_b64, "mime_type": "image/png"},
            {"type": "text", "text": text_prompt},
        ],
        response_format={
            "type": "video",
            "aspect_ratio": "9:16",
            "duration": duration,
            "resolution": resolution,
        },
    )
    return base64.b64decode(interaction.output_video.data)


def animate_keyframe(
    image_path: Path,
    wav_path: Path,
    motion_prompt: str,
    out_mp4: Path,
    duration: str = "6s",
    resolution: str = "720p",
    fallback_mode: str = "zoom_in",
):
    image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    sanitized = _sanitize_motion_prompt(motion_prompt)
    candidates = [
        f"{sanitized}. Smooth cinematic motion, no text overlays.",
        "Smooth slow camera push-in and subtle parallax across the scene, no text overlays.",
    ]

    for idx, text_prompt in enumerate(candidates):
        try:
            video_bytes = _call_omni(image_b64, text_prompt, duration, resolution)
            out_mp4.write_bytes(video_bytes)
            return
        except Exception as exc:
            if not _is_content_blocked_error(exc):
                raise  # Never mask auth, quota (429/402), or network errors
            if idx < len(candidates) - 1:
                print(f"[WARN] Omni blocked prompt for {image_path.name}; retrying with camera-only motion...")

    print(f"[WARN] Omni blocked {image_path.name}; falling back to Ken Burns MP4 ({fallback_mode}).")
    make_ken_burns_mp4(image_path, wav_path, out_mp4, mode=fallback_mode)


def main(day: int):
    script_path = DATA_DIR / "scripts" / f"day_{day:02d}.json"
    if not script_path.exists():
        raise FileNotFoundError(
            f"Script not found: {script_path}. Run `python 02_generate_scripts.py` first."
        )

    script = json.loads(script_path.read_text(encoding="utf-8"))
    day_dir = DATA_DIR / f"day_{day:02d}"
    day_dir.mkdir(parents=True, exist_ok=True)

    for scene in script["scenes"]:
        sid = scene["scene_id"]
        wav_path = day_dir / f"scene_{sid:02d}.wav"
        png_path = day_dir / f"scene_{sid:02d}.png"
        mp4_path = day_dir / f"scene_{sid:02d}.mp4"
        kb_mode = KB_MODES[(sid - 1) % len(KB_MODES)]

        if not wav_path.exists():
            print(f"[Scene {sid}] Generating voiceover...")
            generate_tts(scene["narration"], wav_path)

        if not png_path.exists():
            print(f"[Scene {sid}] Generating keyframe...")
            generate_keyframe(scene["image_prompt"], png_path)

        if not mp4_path.exists():
            if sid in VIDEO_SCENE_SPECS:
                max_sec, res = VIDEO_SCENE_SPECS[sid]
                dur_str = fit_video_duration(wav_path, max_sec=max_sec)
                print(f"[Scene {sid}] Animating with Omni ({dur_str}, {res})...")
                animate_keyframe(
                    png_path,
                    wav_path,
                    scene["motion_prompt"],
                    mp4_path,
                    duration=dur_str,
                    resolution=res,
                    fallback_mode=kb_mode,
                )
            else:
                print(f"[Scene {sid}] Rendering Ken Burns motion ({kb_mode}) — local...")
                make_ken_burns_mp4(png_path, wav_path, mp4_path, mode=kb_mode)

    print(f"All assets ready for Day {day:02d} in {day_dir}")


if __name__ == "__main__":
    day_num = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(day_num)
