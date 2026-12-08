"""Loads config/settings.yaml and the character bible, and resolves project paths."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def project_path(p: str | Path) -> Path:
    """Turn a path from a config file into an absolute path inside the project."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class Settings:
    raw: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        return self.raw.get(name, {})

    @property
    def output_dir(self) -> Path:
        return project_path(self.raw["paths"]["output_dir"])

    @property
    def cache_dir(self) -> Path:
        return project_path(self.raw["paths"]["cache_dir"])

    @property
    def models_dir(self) -> Path:
        return project_path(self.raw["paths"]["models_dir"])

    @property
    def database(self) -> Path:
        return project_path(self.raw["paths"]["database"])

    @property
    def video(self) -> dict[str, Any]:
        return self.section("video")

    @property
    def audio(self) -> dict[str, Any]:
        return self.section("audio")


@lru_cache(maxsize=4)
def load_settings(path: str | None = None) -> Settings:
    cfg = project_path(path or "config/settings.yaml")
    with open(cfg, encoding="utf-8") as fh:
        return Settings(yaml.safe_load(fh))


@lru_cache(maxsize=4)
def load_characters(path: str | None = None) -> dict[str, Any]:
    cfg = project_path(path or "assets/characters/characters.yaml")
    with open(cfg, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
