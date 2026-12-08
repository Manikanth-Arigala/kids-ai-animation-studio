"""Fast unit tests (no voices, no rendering). Run:  pytest -q"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from studio.animate import SceneCamera, view_box
from studio.audio import SR, generate_music, sfx
from studio.memory import StoryMemory
from studio.metadata import chapters, youtube_metadata
from studio.models import load_episode
from studio.storyboard import detect_panels
from studio.subtitles import _ts, write_srt
from studio.voices import compute_timeline

EP = "episodes/ep001_alphabet_adventure.yaml"


def _timed_episode():
    ep = load_episode(EP)
    for ln in ep.all_lines():
        ln.duration = 0.4 * len(ln.text.split())
    compute_timeline(ep, 0.5, 1.3)
    return ep


def test_episode_loads_with_ten_story_scenes():
    ep = load_episode(EP)
    assert ep.title.startswith("Leo Meets Mia")
    assert [s.id for s in ep.scenes] == list(range(11))  # title card + scenes 1-10
    assert {ln.speaker for ln in ep.all_lines()} <= {"leo", "mia", "narrator"}


def test_storyboard_has_nine_panels():
    img = Image.open("assets/reference/leo_mia_storyboard.png")
    boxes = detect_panels(img)
    assert len(boxes) == 9
    assert all(300 < (b[2] - b[0]) < 600 for b in boxes)


def test_timeline_is_continuous():
    ep = _timed_episode()
    t = 0.0
    for s in ep.scenes:
        assert abs(s.start - t) < 1e-6
        assert all(s.start <= ln.start < s.start + s.duration for ln in s.lines)
        t += s.duration
    assert 120 < ep.duration < 240


def test_memory_saves_and_detects_repetition(tmp_path: Path):
    mem = StoryMemory(tmp_path / "m.db")
    ep = load_episode(EP)
    mem.save_episode(ep, status="draft")
    assert mem.episode("ep001")["title"] == ep.title
    assert len(mem.dialogue("ep001")) == len(ep.all_lines())
    hits = mem.check_repetition("Leo Meets Mia the Alphabet Adventure", ep.plot, ep.educational_topics)
    assert hits and hits[0]["id"] == "ep001"
    assert not mem.check_repetition("Sammy the Seal's Ocean Party", "A seal throws a birthday party under the sea.")
    mem.set_status("ep001", "approved", "looks great")
    assert mem.episode("ep001")["status"] == "approved"
    assert mem.next_episode_number("education") == 2


def test_camera_moves_stay_inside_image():
    ep = _timed_episode()
    for s in ep.scenes:
        cam = SceneCamera(s)
        for t in np.linspace(0, s.duration, 25):
            x0, y0, w, h = view_box(2220, 1232, cam.at(float(t)), 16 / 9)
            assert x0 >= -1e-6 and y0 >= -1e-6 and x0 + w <= 2220 + 1e-6 and y0 + h <= 1232 + 1e-6


def test_audio_generators():
    m = generate_music(5.0)
    assert len(m) == 5 * SR and np.abs(m).max() <= 1.0
    for name in ["chime", "ding", "sparkle", "pop", "boing", "school_bell", "meow"]:
        assert np.isfinite(sfx(name)).all()


def test_subtitles_and_metadata(tmp_path: Path):
    ep = _timed_episode()
    srt = write_srt(ep, tmp_path / "s.srt").read_text()
    assert srt.startswith("1\n00:00:00,")
    assert _ts(61.5) == "00:01:01,500"
    meta = youtube_metadata(ep)
    assert len(meta["title"]) <= 100 and meta["made_for_kids"] and meta["privacy"] == "private"
    ch = chapters(ep)
    assert ch[0][0] == 0 and all(b[0] - a[0] >= 10 for a, b in zip(ch, ch[1:]))
