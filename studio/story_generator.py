"""Story + script generator using a local LLM through Ollama (free, offline).

Flow: read the story memory -> pick a topic not used yet -> ask the LLM for a full episode in our
YAML/JSON episode format -> check it against memory for repetition -> retry if too similar ->
save it to episodes/<id>.yaml for you to review before production.
"""
from __future__ import annotations

import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from .config import load_characters, load_settings, project_path
from .memory import StoryMemory
from .models import episode_from_dict

log = logging.getLogger(__name__)

EDUCATION_CURRICULUM = [
    "alphabet A B C", "alphabet D E F", "alphabet G H I", "numbers 1 to 5", "numbers 6 to 10",
    "colours red blue yellow", "colours green orange purple", "shapes circle square triangle",
    "farm animals", "jungle animals", "sea animals", "saying please and thank you", "sharing toys",
    "taking turns", "telling the truth", "washing hands", "days of the week", "weather",
    "the five senses", "plants need water and sun", "big and small", "counting by twos",
    "simple addition", "opposites", "helping at home", "being a good friend", "solving a puzzle together",
]
STORY_THEMES = ["animal adventure", "magical kingdom", "friendship story", "bedtime story",
                "moral story", "fantasy adventure"]

EPISODE_SCHEMA_HINT = """{
  "title": "...", "plot": "2-3 sentences", "lesson": "one sentence",
  "educational_topics": ["..."], "characters": ["leo", "mia"], "locations": ["..."],
  "scenes": [
    {"id": 1, "name": "short scene name",
     "image_prompt": "visual description of the scene for the illustrator: setting, poses, expressions, camera",
     "lines": [{"speaker": "narrator|leo|mia", "text": "..."}]}
  ]
}"""


def _ollama(prompt: str, system: str, cfg: dict[str, Any]) -> str:
    payload = {"model": cfg["model"], "prompt": prompt, "system": system, "format": "json", "stream": False,
               "options": {"temperature": cfg.get("temperature", 0.8), "num_ctx": 8192}}
    req = urllib.request.Request(f"{cfg['host'].rstrip('/')}/api/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["response"]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


class StoryGenerator:
    def __init__(self, memory: StoryMemory | None = None):
        self.settings = load_settings()
        self.memory = memory or StoryMemory(self.settings.database)
        self.llm = self.settings.section("llm")

    def next_topic(self, channel: str) -> str:
        used = " ".join(self.memory.used_topics(channel)).lower()
        pool = EDUCATION_CURRICULUM if channel == "education" else STORY_THEMES
        for t in pool:
            if t.lower() not in used:
                return t
        return pool[self.memory.next_episode_number(channel) % len(pool)]

    def _prompt(self, channel: str, topic: str, scenes: int, minutes: float, avoid: list[str]) -> tuple[str, str]:
        bible = load_characters()["characters"]
        if channel == "education":
            cast = (f"Leo: {bible['leo']['personality']}. Mia: {bible['mia']['personality']}. "
                    "Leo is cheeky at first; Mia teaches him something; Leo learns and they stay friends.")
        else:
            cast = "Create brand-new original characters (animals, children, magical beings). Describe each one's look."
        system = ("You are a head writer for a premium preschool TV show (ages 3-7). You write warm, funny, "
                  "original episodes with a clear beginning, middle and end, short simple sentences, gentle humour, "
                  "and one clear lesson. Never violent or scary. Reply with JSON only.")
        prompt = (
            f"Write a new {'educational cartoon' if channel == 'education' else 'original story'} episode.\n"
            f"Topic/theme: {topic}\nCharacters: {cast}\n"
            f"Length: about {minutes} minutes of dialogue, {scenes} scenes, 2-5 lines per scene, a narrator may speak.\n"
            f"Previous episodes (DO NOT repeat their plots, jokes, settings or titles):\n"
            f"{self.memory.recent_summary(channel)}\n"
            + (f"Your last attempt was too similar to: {', '.join(avoid)}. Make it clearly different.\n" if avoid else "")
            + f"Return JSON exactly in this shape:\n{EPISODE_SCHEMA_HINT}"
        )
        return system, prompt

    def generate(self, channel: str = "education", topic: str | None = None, scenes: int = 10,
                 minutes: float = 3.0, max_attempts: int = 3) -> Path:
        topic = topic or self.next_topic(channel)
        number = self.memory.next_episode_number(channel)
        avoid: list[str] = []
        data: dict[str, Any] = {}
        for attempt in range(1, max_attempts + 1):
            system, prompt = self._prompt(channel, topic, scenes, minutes, avoid)
            if self.llm.get("backend") == "ollama":
                log.info("Asking Ollama (%s) for a '%s' episode, attempt %d", self.llm["model"], topic, attempt)
                data = json.loads(_ollama(prompt, system, self.llm))
            else:
                data = self._offline_episode(channel, topic)
            similar = self.memory.check_repetition(data.get("title", ""), data.get("plot", ""),
                                                   data.get("educational_topics"))
            if not similar:
                break
            avoid = [s["title"] for s in similar]
            log.warning("Too similar to %s - retrying", avoid)

        prefix = "ep" if channel == "education" else "st"
        data.update({"id": f"{prefix}{number:03d}", "channel": channel, "episode_number": number,
                     "music": "playful" if channel == "education" else "calm"})
        for i, s in enumerate(data.get("scenes", [])):
            s.setdefault("id", i + 1)
            s.setdefault("camera", [0.5, 0.5, 1.0])
        episode_from_dict(data)  # validates the structure
        out = project_path("episodes") / f"{data['id']}_{_slug(data.get('title', topic))}.yaml"
        out.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")
        log.info("Episode script written: %s", out)
        return out

    @staticmethod
    def _offline_episode(channel: str, topic: str) -> dict[str, Any]:
        """Tiny template episode so the pipeline can be tested without an LLM."""
        return {
            "title": f"Leo and Mia Learn {topic.title()}",
            "plot": f"Leo thinks {topic} is boring until Mia turns it into a game in the playground.",
            "lesson": "Learning is more fun when we help each other.",
            "educational_topics": [topic], "characters": ["leo", "mia"], "locations": ["playground"],
            "scenes": [
                {"id": 1, "name": "A boring morning", "image_prompt": "Leo yawning on a bench in a sunny playground",
                 "lines": [{"speaker": "leo", "text": f"Today we learn {topic}? Boring!"}]},
                {"id": 2, "name": "Mia's game", "image_prompt": "Mia smiling, holding colourful cards, Leo curious",
                 "lines": [{"speaker": "mia", "text": f"Let's make {topic} a game, Leo!"},
                           {"speaker": "leo", "text": "A game? Okay, let's play!"}]},
            ],
        }
