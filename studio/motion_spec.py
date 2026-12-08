"""MotionSpec: the `motion:` block of a scene (see studio/motion.py for the full description)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MotionSpec:
    prompt: str = ""
    seconds: float = 5.0
    loop: str = "hold"
    start: float = 0.0
    seed: int | None = None
    clip: str | None = None

    @classmethod
    def from_value(cls, v: Any) -> "MotionSpec | None":
        if not v:
            return None
        if isinstance(v, str):
            return cls(prompt=v)
        spec = cls(**{k: v[k] for k in ("prompt", "seconds", "loop", "start", "seed", "clip") if k in v})
        if spec.loop not in ("hold", "pingpong"):
            raise ValueError(f"motion.loop must be 'hold' or 'pingpong', got {spec.loop!r}")
        if not spec.prompt and not spec.clip:
            raise ValueError("motion needs a prompt (to generate) or a clip (to use your own video)")
        return spec
