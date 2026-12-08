"""STORY MEMORY - SQLite database of every episode we have produced.

Stores titles, plots, lessons, topics, characters, locations, scenes and every line of dialogue,
plus the production status of each episode. The story generator calls `check_repetition()` and
`recent_summary()` before it writes a new episode, so new stories avoid repeating old ones.
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import Episode

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id              TEXT PRIMARY KEY,
    channel         TEXT NOT NULL,            -- education | stories
    kind            TEXT NOT NULL DEFAULT 'long',  -- long | short
    episode_number  INTEGER,
    title           TEXT NOT NULL,
    plot            TEXT,
    lesson          TEXT,
    topics          TEXT,                     -- JSON list
    characters      TEXT,                     -- JSON list
    locations       TEXT,                     -- JSON list
    script          TEXT,
    status          TEXT NOT NULL DEFAULT 'draft',  -- draft | in_production | ready_for_review | approved | rejected
    video_path      TEXT,
    duration        REAL,
    review_notes    TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scenes (
    episode_id   TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    scene_no     INTEGER NOT NULL,
    name         TEXT,
    description  TEXT,
    image_path   TEXT,
    PRIMARY KEY (episode_id, scene_no)
);
CREATE TABLE IF NOT EXISTS dialogue (
    episode_id  TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    scene_no    INTEGER NOT NULL,
    line_no     INTEGER NOT NULL,
    speaker     TEXT NOT NULL,
    text        TEXT NOT NULL,
    PRIMARY KEY (episode_id, scene_no, line_no)
);
CREATE TABLE IF NOT EXISTS production_steps (
    episode_id  TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    step        TEXT NOT NULL,
    status      TEXT NOT NULL,       -- pending | running | done | failed | skipped
    detail      TEXT,
    updated_at  TEXT NOT NULL,
    PRIMARY KEY (episode_id, step)
);
"""

PIPELINE_STEPS = [
    "script", "memory", "characters", "illustrations", "motion", "voices",
    "subtitles", "music_sfx", "animation", "assembly", "metadata", "thumbnail",
]

STOPWORDS = set(
    "a an the and or but to of in on at for with is are was were be he she it they them his her "
    "their this that who what when then so as by from into up out about very not no yes i you we "
    "our my your me can will do does did has have had one two all some little big".split()
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in STOPWORDS and len(w) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class StoryMemory:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ write
    def save_episode(self, ep: Episode, kind: str = "long", status: str | None = None) -> None:
        """Insert or update an episode with all its scenes and dialogue."""
        now = _now()
        with self._conn() as c:
            row = c.execute("SELECT status, created_at FROM episodes WHERE id=?", (ep.id,)).fetchone()
            created = row["created_at"] if row else now
            new_status = status or (row["status"] if row else "draft")
            c.execute(
                """INSERT OR REPLACE INTO episodes
                   (id, channel, kind, episode_number, title, plot, lesson, topics, characters, locations,
                    script, status, video_path, duration, review_notes, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,
                           (SELECT video_path FROM episodes WHERE id=?),
                           (SELECT duration FROM episodes WHERE id=?),
                           (SELECT review_notes FROM episodes WHERE id=?), ?, ?)""",
                (ep.id, ep.channel, kind, ep.episode_number, ep.title, ep.plot, ep.lesson,
                 json.dumps(ep.educational_topics), json.dumps(ep.characters), json.dumps(ep.locations),
                 ep.script_text(), new_status, ep.id, ep.id, ep.id, created, now),
            )
            c.execute("DELETE FROM scenes WHERE episode_id=?", (ep.id,))
            c.execute("DELETE FROM dialogue WHERE episode_id=?", (ep.id,))
            for s in ep.scenes:
                desc = " ".join(f"{ln.speaker}: {ln.text}" for ln in s.lines)
                c.execute("INSERT INTO scenes (episode_id, scene_no, name, description, image_path) VALUES (?,?,?,?,?)",
                          (ep.id, s.id, s.name, desc, s.image))
                for i, ln in enumerate(s.lines):
                    c.execute("INSERT INTO dialogue VALUES (?,?,?,?,?)", (ep.id, s.id, i, ln.speaker, ln.text))

    def set_status(self, episode_id: str, status: str, notes: str | None = None) -> None:
        with self._conn() as c:
            c.execute("UPDATE episodes SET status=?, review_notes=COALESCE(?, review_notes), updated_at=? WHERE id=?",
                      (status, notes, _now(), episode_id))

    def set_video(self, episode_id: str, video_path: str, duration: float) -> None:
        with self._conn() as c:
            c.execute("UPDATE episodes SET video_path=?, duration=?, updated_at=? WHERE id=?",
                      (str(video_path), duration, _now(), episode_id))

    def set_step(self, episode_id: str, step: str, status: str, detail: str = "") -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO production_steps VALUES (?,?,?,?,?)",
                      (episode_id, step, status, detail, _now()))

    # ------------------------------------------------------------------- read
    def episodes(self, channel: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM episodes" + (" WHERE channel=?" if channel else "") + " ORDER BY created_at DESC"
        with self._conn() as c:
            rows = c.execute(q, (channel,) if channel else ()).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("topics", "characters", "locations"):
                d[k] = json.loads(d[k] or "[]")
            out.append(d)
        return out

    def episode(self, episode_id: str) -> dict[str, Any] | None:
        return next((e for e in self.episodes() if e["id"] == episode_id), None)

    def dialogue(self, episode_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM dialogue WHERE episode_id=? ORDER BY scene_no, line_no", (episode_id,))]

    def scenes(self, episode_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT * FROM scenes WHERE episode_id=? ORDER BY scene_no", (episode_id,))]

    def steps(self, episode_id: str) -> dict[str, dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM production_steps WHERE episode_id=?", (episode_id,)).fetchall()
        return {r["step"]: dict(r) for r in rows}

    def used_topics(self, channel: str) -> list[str]:
        return sorted({t for e in self.episodes(channel) for t in e["topics"]})

    def next_episode_number(self, channel: str) -> int:
        nums = [e["episode_number"] or 0 for e in self.episodes(channel) if e["kind"] == "long"]
        return (max(nums) if nums else 0) + 1

    # ------------------------------------------------------- repetition check
    def check_repetition(self, title: str, plot: str, topics: list[str] | None = None,
                         exclude_id: str | None = None, threshold: float = 0.35) -> list[dict[str, Any]]:
        """Return previous episodes that look too similar to a proposed one, most similar first.

        Score = 0.7 * keyword overlap (title + plot + topics, ignoring the recurring characters' names)
              + 0.3 * topic overlap.  Overlap = shared words / words in the smaller text, so a one-line idea
        can be compared fairly with a long stored plot. (A later upgrade can use Ollama embeddings.)
        """
        names = {n.lower() for n in self._character_names()}
        idea = (_words(f"{title} {plot} {' '.join(topics or [])}")) - names
        topic_set = {t.lower() for t in (topics or [])}
        hits = []
        for e in self.episodes():
            if e["id"] == exclude_id:
                continue
            past = _words(f"{e['title']} {e['plot']} {' '.join(e['topics'])}") - names
            overlap = len(idea & past) / min(len(idea), len(past)) if idea and past else 0.0
            score = 0.7 * overlap + 0.3 * jaccard(topic_set, {t.lower() for t in e["topics"]})
            if score >= threshold:
                hits.append({"id": e["id"], "title": e["title"], "score": round(score, 3),
                             "shared_words": sorted(idea & past)[:12]})
        return sorted(hits, key=lambda h: -h["score"])

    @staticmethod
    def _character_names() -> list[str]:
        try:
            from .config import load_characters
            return [c.get("name", k) for k, c in load_characters()["characters"].items()]
        except Exception:
            return []

    def recent_summary(self, channel: str, limit: int = 30) -> str:
        """Compact text of past episodes, injected into the LLM prompt so it avoids repeats."""
        lines = []
        for e in self.episodes(channel)[:limit]:
            lines.append(f"- \"{e['title']}\" | topics: {', '.join(e['topics'])} | "
                         f"places: {', '.join(e['locations'])} | plot: {e['plot'][:220]}")
        return "\n".join(lines) or "(no previous episodes)"
