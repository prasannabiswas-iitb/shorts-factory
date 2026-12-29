import json
import sys
from pathlib import Path

from google.genai import types
from pydantic import BaseModel

from config import DATA_DIR, TEXT_MODEL, TOPICS_FILE, client

HOOK_FORMATS = [
    {
        "name": "Constraint-Cascade",
        "rules": "Start with an impossible design challenge. Every fix introduces a new problem. Hide the subject's name until Scene 10.",
    },
    {
        "name": "Impossible Paradox",
        "rules": "Open with a contradiction that seems to violate physics or biology, then peel back the exact mechanism that makes it real.",
    },
    {
        "name": "Remove One Thing",
        "rules": "Start by deleting one crucial feature of the subject and show the chain reaction of failures before revealing how it actually works.",
    },
    {
        "name": "Scale Shock",
        "rules": "Anchor the viewer with an everyday object comparison in Scene 1, then escalate the scale step by step until the final mind-bending number.",
    },
    {
        "name": "Survive 60 Seconds",
        "rules": "Put the viewer directly inside the environment in second person ('You step out...'). Escalate hazards chronologically, then show how life or matter adapts.",
    },
    {
        "name": "Ancient Hack",
        "rules": "Contrast a modern high-tech method with a deceptively simple ancient or natural trick that solved the same problem with zero modern tools.",
    },
    {
        "name": "Evolution Speedrun",
        "rules": "Start with an ordinary ancestor or baseline state and fast-forward through 4-5 rapid mutations or stages until it becomes the final subject.",
    },
    {
        "name": "Myth-Buster",
        "rules": "Open with the common misconception everyone believes, immediately break it with a concrete fact, and walk through what actually happens.",
    },
    {
        "name": "Hidden Weapon",
        "rules": "Introduce something that looks ordinary at normal speed, then 'zoom in' or 'slow time down' to reveal the extreme physics happening underneath.",
    },
    {
        "name": "Reverse Timeline",
        "rules": "Show the finished structure or phenomenon first, then strip it backward step by step to expose the hidden foundation that holds it together.",
    },
]


class Scene(BaseModel):
    scene_id: int
    narration: str          # 1-2 punchy sentences (~14-16 words for ~70-75s total)
    image_prompt: str       # Specific visual subject for Nano Banana keyframe
    motion_prompt: str      # Camera/subject motion for Omni video generation (no real people's names)


class ShortScript(BaseModel):
    day: int
    title: str
    hook_format: str
    scenes: list[Scene]
    what_we_simplified: str  # 1-2 sentences noting any scientific/historical simplifications
    hashtags: list[str]


def resolve_topics_file() -> Path:
    for candidate in (
        TOPICS_FILE,
        DATA_DIR / "topics_60_days.json",
        DATA_DIR / "topics_30_days.json",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No topic calendar found in {DATA_DIR}. Run `python 01_generate_topics.py` first."
    )


def research_with_grounding(topic: dict) -> tuple[str, list[dict]]:
    """Uses Google Search grounding to gather verified facts and real source URLs."""
    query = (
        f"Provide 6-8 accurate, verifiable scientific or historical facts with specific numbers "
        f"about: {topic['final_reveal']} ({topic['category']}). "
        f"Focus on the mechanics behind: {topic['hook_constraint']}."
    )
    response = client.models.generate_content(
        model=TEXT_MODEL,
        contents=query,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
        ),
    )

    sources = []
    seen_urls = set()
    metadata = response.candidates[0].grounding_metadata
    if metadata and metadata.grounding_chunks:
        for chunk in metadata.grounding_chunks:
            if chunk.web and chunk.web.uri and chunk.web.uri not in seen_urls:
                seen_urls.add(chunk.web.uri)
                sources.append({
                    "title": chunk.web.title or "Reference",
                    "url": chunk.web.uri,
                })

    return response.text, sources[:5]


def generate_script(topic: dict, hook_fmt: dict, research_notes: str) -> ShortScript:
    """Formats grounded research into a strict 10-scene JSON script."""
    prompt = f"""
    Write a ~70-second YouTube Short script using ONLY the verified facts below.

    Day: {topic['day']}
    Category: {topic['category']}
    Subject: {topic['final_reveal']}
    Core Hook Idea: {topic['hook_constraint']}
    Assigned Storytelling Format: {hook_fmt['name']}
    Format Rules: {hook_fmt['rules']}

    Verified Research Notes:
    {research_notes}

    Strict Requirements:
    - Exactly 10 scenes, 145-165 total narration words, plain everyday language.
    - Every scene needs a concrete visual description (image_prompt) and subtle camera/subject motion (motion_prompt).
    - Do NOT include real people's names in motion_prompt (use camera directions like 'slow push-in', 'smooth pan').
    - Do not invent statistics that are not in the research notes.
    - Include a brief 'what_we_simplified' note for scientific/historical transparency.
    """

    response = client.models.generate_content(
        model=TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ShortScript,
        ),
    )
    return ShortScript.model_validate_json(response.text)


def build_youtube_description(script: ShortScript, sources: list[dict]) -> str:
    """Builds a ready-to-paste YouTube description with citations."""
    lines = [
        script.title,
        "",
        f"What we simplified: {script.what_we_simplified}",
        "",
        "Sources:",
    ]
    for src in sources:
        lines.append(f"• {src['title']} — {src['url']}")
    lines.append("")
    clean_tags = [f"#{tag.strip().lstrip('#')}" for tag in script.hashtags if tag.strip()]
    lines.append(" ".join(clean_tags))
    return "\n".join(lines)


def main(target_day: int | None = None):
    topics_path = resolve_topics_file()
    topics = json.loads(topics_path.read_text(encoding="utf-8"))["topics"]
    scripts_dir = DATA_DIR / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    for idx, topic in enumerate(topics):
        if target_day is not None and topic["day"] != target_day:
            continue

        out_file = scripts_dir / f"day_{topic['day']:02d}.json"
        if out_file.exists():
            print(f"Day {topic['day']:02d}: {out_file.name} already exists, skipping.")
            continue

        hook_fmt = HOOK_FORMATS[idx % len(HOOK_FORMATS)]
        print(f"Day {topic['day']:02d} [{hook_fmt['name']}]: Researching '{topic['final_reveal']}'...")
        research_notes, sources = research_with_grounding(topic)

        script = generate_script(topic, hook_fmt, research_notes)
        payload = script.model_dump()
        payload["sources"] = sources
        payload["youtube_description"] = build_youtube_description(script, sources)

        out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  Saved {out_file.name} with {len(sources)} sources.")


if __name__ == "__main__":
    day_arg = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(day_arg)
