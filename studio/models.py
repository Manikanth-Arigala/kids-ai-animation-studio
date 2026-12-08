"""Episode / Scene / Line data structures and the YAML episode loader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import project_path
from .motion_spec import MotionSpec

Camera = tuple[float, float, float]  # centre_x, centre_y, zoom  (0-1 panel coordinates)


@dataclass
class Line:
    speaker: str
    text: str
    focus: Camera | None = None
    sfx: str | None = None
    effect: str | None = None
    # filled in by the voice step
    audio_path: Path | None = None
    duration: float = 0.0
    start: float = 0.0  # seconds from the start of the episode


@dataclass
class Scene:
    id: int
    name: str
    lines: list[Line]
    panel: int | None = None
    image: str | None = None
    image_prompt: str = ""
    motion: Any = None  # MotionSpec (see studio/motion.py) - optional AI moving shot
    camera: Camera = (0.5, 0.5, 1.0)
    sfx: str | None = None
    # filled in by the timing step
    start: float = 0.0
    duration: float = 0.0


@dataclass
class Episode:
    id: str
    channel: str
    title: str
    scenes: list[Scene]
    episode_number: int = 0
    storyboard: str | None = None
    educational_topics: list[str] = field(default_factory=list)
    lesson: str = ""
    characters: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    plot: str = ""
    music: str = "playful"
    short_scenes: list[int] = field(default_factory=list)
    thumbnail_text: str = ""
    thumbnail_scene: int | None = None
    source_file: Path | None = None

    @property
    def duration(self) -> float:
        return sum(s.duration for s in self.scenes)

    def all_lines(self) -> list[Line]:
        return [ln for s in self.scenes for ln in s.lines]

    def script_text(self) -> str:
        out = []
        for s in self.scenes:
            out.append(f"[Scene {s.id}: {s.name}]")
            out += [f"{ln.speaker.upper()}: {ln.text}" for ln in s.lines]
            out.append("")
        return "\n".join(out)


def _cam(v: Any, default: Camera | None) -> Camera | None:
    if v is None:
        return default
    if len(v) != 3:
        raise ValueError(f"camera/focus must be [x, y, zoom], got {v}")
    return (float(v[0]), float(v[1]), float(v[2]))


def episode_from_dict(d: dict[str, Any], source: Path | None = None) -> Episode:
    scenes = []
    for s in d["scenes"]:
        lines = [
            Line(
                speaker=str(ln["speaker"]).lower(),
                text=str(ln["text"]).strip(),
                focus=_cam(ln.get("focus"), None),
                sfx=ln.get("sfx"),
                effect=ln.get("effect"),
            )
            for ln in s.get("lines", [])
        ]
        scenes.append(
            Scene(
                id=int(s["id"]),
                name=str(s.get("name", f"Scene {s['id']}")),
                lines=lines,
                panel=s.get("panel"),
                image=s.get("image"),
                image_prompt=str(s.get("image_prompt", "")),
                motion=MotionSpec.from_value(s.get("motion")),
                camera=_cam(s.get("camera"), (0.5, 0.5, 1.0)),
                sfx=s.get("sfx"),
            )
        )
    return Episode(
        id=str(d["id"]),
        channel=str(d.get("channel", "education")),
        title=str(d["title"]),
        scenes=scenes,
        episode_number=int(d.get("episode_number", 0)),
        storyboard=d.get("storyboard"),
        educational_topics=list(d.get("educational_topics", [])),
        lesson=str(d.get("lesson", "")),
        characters=list(d.get("characters", [])),
        locations=list(d.get("locations", [])),
        plot=str(d.get("plot", "")).strip(),
        music=str(d.get("music", "playful")),
        short_scenes=[int(x) for x in d.get("short_scenes", [])],
        thumbnail_text=str(d.get("thumbnail_text", "")),
        thumbnail_scene=d.get("thumbnail_scene"),
        source_file=source,
    )


def load_episode(path: str | Path) -> Episode:
    path = project_path(path)
    with open(path, encoding="utf-8") as fh:
        return episode_from_dict(yaml.safe_load(fh), source=path)
