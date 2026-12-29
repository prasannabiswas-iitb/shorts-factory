import json
import os
import re
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
    concatenate_videoclips,
)
from config import DATA_DIR


def load_caption_font(font_size: int) -> ImageFont.ImageFont:
    for path in (
        # Windows
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        # macOS
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size=font_size)
    return ImageFont.load_default()


def split_caption_chunks(text: str, max_words: int = 6) -> list[str]:
    """Splits narration into balanced 4-6 word chunks so captions stay 1-2 lines."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    chunks: list[str] = []
    for sent in sentences:
        words = sent.split()
        if len(words) <= max_words:
            chunks.append(sent)
        else:
            n = (len(words) + max_words - 1) // max_words
            step = (len(words) + n - 1) // n
            for i in range(0, len(words), step):
                chunks.append(" ".join(words[i : i + step]))
    return chunks or ([text.strip()] if text.strip() else [])


def render_caption_rgba(
    text: str,
    frame_w: int,
    max_width_ratio: float = 0.78,  # Leaves ~11% margin on both left and right
    font_size: int | None = None,
    stroke_ratio: float = 0.085,
) -> np.ndarray:
    """Renders word-wrapped RGBA text measured WITH stroke_width so edges cannot clip."""
    if font_size is None:
        font_size = max(28, int(round(frame_w * 0.048)))  # ~52px at 1080w
    font = load_caption_font(font_size)
    stroke_w = max(2, int(round(font_size * stroke_ratio)))
    max_text_w = int(frame_w * max_width_ratio)
    pad = stroke_w * 3 + 18

    dummy = ImageDraw.Draw(Image.new("RGBA", (10, 10), (0, 0, 0, 0)))

    def wrap_lines(f, sw):
        words = text.split()
        lines, cur = [], words[0]
        for w in words[1:]:
            trial = f"{cur} {w}"
            b = dummy.textbbox((0, 0), trial, font=f, stroke_width=sw)
            if (b[2] - b[0]) <= max_text_w:
                cur = trial
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        return lines

    lines = wrap_lines(font, stroke_w)
    # Shrink slightly only if a single very long word exceeds max_text_w
    while font_size > 24 and any(
        (
            dummy.textbbox((0, 0), ln, font=font, stroke_width=stroke_w)[2]
            - dummy.textbbox((0, 0), ln, font=font, stroke_width=stroke_w)[0]
        )
        > max_text_w
        for ln in lines
    ):
        font_size -= 2
        font = load_caption_font(font_size)
        stroke_w = max(2, int(round(font_size * stroke_ratio)))
        pad = stroke_w * 3 + 18
        lines = wrap_lines(font, stroke_w)

    bboxes = [dummy.textbbox((0, 0), ln, font=font, stroke_width=stroke_w) for ln in lines]
    heights = [b[3] - b[1] for b in bboxes]
    line_gap = int(font_size * 0.26)
    canvas_h = sum(heights) + line_gap * max(0, len(lines) - 1) + pad * 2

    img = Image.new("RGBA", (frame_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    y = pad
    for ln, b, lh in zip(lines, bboxes, heights):
        lw = b[2] - b[0]
        x = (frame_w - lw) // 2 - b[0]  # Compensates for negative stroke/bearing offset
        draw.text(
            (x, y - b[1]),
            ln,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=stroke_w,
            stroke_fill=(0, 0, 0, 255),
        )
        y += lh + line_gap

    return np.array(img)


def build_caption_clips(
    text: str,
    duration: float,
    frame_size: tuple[int, int],
    y_bottom_ratio: float = 0.68,  # Keeps bottom ~32% clear for Shorts/Reels UI
    max_words: int = 6,
) -> list:
    """Returns timed ImageClip chunks anchored cleanly inside the vertical safe zone."""
    chunks = split_caption_chunks(text, max_words=max_words)
    if not chunks or duration <= 0:
        return []

    frame_w, frame_h = frame_size
    total_chars = max(1, sum(len(c) for c in chunks))

    clips = []
    t = 0.0
    for i, chunk in enumerate(chunks):
        chunk_dur = (
            (duration - t)
            if i == len(chunks) - 1
            else duration * (len(chunk) / total_chars)
        )
        arr = render_caption_rgba(chunk, frame_w=frame_w)
        y_top = max(0, int(frame_h * y_bottom_ratio) - arr.shape[0])

        clip = (
            ImageClip(arr)
            .with_start(t)
            .with_duration(chunk_dur)
            .with_position((0, y_top))
        )
        clips.append(clip)
        t += chunk_dur
    return clips


def assemble_day(day: int):
    script_path = DATA_DIR / "scripts" / f"day_{day:02d}.json"
    if not script_path.exists():
        raise FileNotFoundError(
            f"Script not found: {script_path}. Run `python 02_generate_scripts.py` first."
        )

    script = json.loads(script_path.read_text(encoding="utf-8"))
    day_dir = DATA_DIR / f"day_{day:02d}"
    out_dir = DATA_DIR / "final"
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_clips = []
    opened_clips = []
    final = None

    try:
        for scene in script["scenes"]:
            sid = scene["scene_id"]
            audio = AudioFileClip(str(day_dir / f"scene_{sid:02d}.wav"))
            raw_video = VideoFileClip(str(day_dir / f"scene_{sid:02d}.mp4"))
            opened_clips.extend([audio, raw_video])

            video = raw_video.without_audio()

            # Trim or speed-adjust video to match exact voiceover duration (+0.15s breathing room)
            target_dur = audio.duration + 0.15
            if video.duration >= target_dur:
                video = video.subclipped(0, target_dur)
            else:
                video = video.with_speed_scaled(video.duration / target_dur)

            video = video.resized((1080, 1920)).with_audio(audio)

            # End captions cleanly right as voiceover finishes (0.15s before cut)
            caption_clips = build_caption_clips(
                text=scene["narration"],
                duration=audio.duration,
                frame_size=video.size,
                y_bottom_ratio=0.68,  # Tune up to 0.72 if you want them lower
            )
            scene_clip = CompositeVideoClip([video, *caption_clips], size=video.size)
            scene_clips.append(scene_clip)

        final = concatenate_videoclips(scene_clips, method="compose")
        out_mp4 = out_dir / f"day_{day:02d}_final.mp4"
        final.write_videofile(
            str(out_mp4),
            fps=30,
            codec="libx264",
            audio_codec="aac",
            bitrate="8000k",
        )

        # Also export the ready-to-paste YouTube description
        desc_path = out_dir / f"day_{day:02d}_description.txt"
        desc_path.write_text(script.get("youtube_description", ""), encoding="utf-8")

        print(f"Exported final Short: {out_mp4}")
        print(f"Exported YouTube description: {desc_path}")
    finally:
        if final is not None:
            final.close()
        for clip in scene_clips:
            clip.close()
        for clip in opened_clips:
            clip.close()


if __name__ == "__main__":
    day_num = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    assemble_day(day_num)
