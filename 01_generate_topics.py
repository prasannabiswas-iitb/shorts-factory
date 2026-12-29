import sys

from google.genai import types
from pydantic import BaseModel

from config import TEXT_MODEL, TOPICS_FILE, client

CATEGORIES = [
    "Cosmos & Astronomy (Nebulae, Black Holes, Exoplanets, Gravity)",
    "Great Scientists & Breakthrough Inventions",
    "Physics & Chemistry Concepts in Everyday Life",
    "Animals, Evolution & Biomechanics",
    "Ancient Wonders & Historical Engineering",
    "Global Economics & Financial History",
]


class TopicItem(BaseModel):
    day: int
    category: str
    title: str
    hook_constraint: str   # e.g. "Build a bird that dives at 200 mph without shattering its skull"
    final_reveal: str      # e.g. "Peregrine Falcon"


class TopicCalendar(BaseModel):
    topics: list[TopicItem]


def main(num_days: int = 30):
    categories_str = ", ".join(CATEGORIES)
    prompt = f"""
    Generate a {num_days}-day YouTube Shorts topic calendar evenly rotating across:
    {categories_str}.

    Every topic MUST follow a high-retention engineering, science, or survival mystery hook:
    - Start with an impossible design challenge, paradox, or survival constraint.
    - Keep the actual subject hidden until the final reveal where appropriate.
    - Make each topic factually accurate and visually concrete.
    - Number the days sequentially from 1 to {num_days}.
    """

    response = client.models.generate_content(
        model=TEXT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TopicCalendar,
        ),
    )

    TOPICS_FILE.write_text(response.text, encoding="utf-8")
    print(f"Saved {num_days}-day topic calendar to {TOPICS_FILE}")


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    main(days)
