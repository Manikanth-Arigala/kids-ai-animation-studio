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


def test_motion_spec_and_wan_graph():
    import json

    import pytest

    from studio.motion import build_wan22_i2v, wan_length
    from studio.motion_spec import MotionSpec

    ep = load_episode(EP)
    shots = [s for s in ep.scenes if s.motion]
    assert len(shots) == 5 and all(s.motion.prompt for s in shots)
    assert wan_length(5, 24) == 121 and wan_length(9, 24) == 121 and (wan_length(2, 24) - 1) % 4 == 0
    with pytest.raises(ValueError):
        MotionSpec.from_value({"prompt": "x", "loop": "bounce"})
    wf = build_wan22_i2v("still.png", "Leo waves", "blurry", 1280, 704, 121, 7)
    types = {n["class_type"] for n in wf.values()}
    assert {"UNETLoader", "CLIPLoader", "VAELoader", "Wan22ImageToVideoLatent", "KSampler", "SaveVideo"} <= types
    for node in wf.values():  # every link points at an existing node
        for v in node["inputs"].values():
            if isinstance(v, list):
                assert v[0] in wf
    json.dumps(wf)


def test_motion_clip_pingpong(tmp_path: Path):
    import subprocess

    from studio.motion import MotionClip
    from studio.motion_spec import MotionSpec

    video = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=128x72:rate=24",
                    "-t", "1", "-pix_fmt", "yuv420p", str(video)], check=True)
    clip = MotionClip(video, (256, 144), MotionSpec(prompt="x", loop="pingpong"), tmp_path / "f")
    n = len(clip.frames)
    assert n == 24 and clip.frame_at(0.1).size == (256, 144)
    assert clip.index_at(n / 24) == n - 2  # bounces back
    hold = MotionClip(video, (256, 144), MotionSpec(prompt="x"), tmp_path / "f")
    assert hold.index_at(10) == n - 1
