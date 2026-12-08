"""2.5D scene animation renderer.

Turns still illustrations into moving shots, like a TV editor working with artwork:
  * a virtual camera that pans and zooms to whoever is speaking (eased moves + slow drift)
  * cross-fades between scenes
  * effects: camera shake (surprise/pain) and sparkles (success)
  * burned-in, colour-coded subtitles
Frames are streamed straight into FFmpeg, so memory use stays low even for long episodes.

Scenes with an AI moving shot (studio/motion.py, Wan 2.2 in ComfyUI) use the clip's frames as the
picture, so characters really move while the camera, subtitles and effects keep working on top.
"""
from __future__ import annotations

import logging
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from .models import Episode, Line, Scene
from .subtitles import caption_image

log = logging.getLogger(__name__)
MOVE_SECONDS = 0.9   # how long a camera move to a new speaker takes
DRIFT_PER_SEC = 0.010  # slow push-in while holding a shot (Ken Burns)


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)  # smoothstep


@dataclass
class Key:
    t: float           # scene-local time the move starts
    cam: tuple[float, float, float]


class SceneCamera:
    """Piecewise camera path for one scene: eased move to each line's focus, then drift."""

    def __init__(self, scene: Scene):
        self.keys = [Key(0.0, scene.camera)]
        for ln in scene.lines:
            if ln.focus:
                self.keys.append(Key(max(0.0, ln.start - scene.start - 0.25), ln.focus))
        self._starts: list[tuple[float, float, float]] = [scene.camera]
        for i in range(1, len(self.keys)):
            self._starts.append(self._eval_segment(i - 1, self.keys[i].t))

    def _held(self, i: int, t: float) -> tuple[float, float, float]:
        k = self.keys[i]
        settle = k.t + (MOVE_SECONDS if i else 0.0)
        x, y, z = k.cam
        return (x, y, z * (1 + DRIFT_PER_SEC * max(0.0, t - settle)))

    def _eval_segment(self, i: int, t: float) -> tuple[float, float, float]:
        if i == 0:
            return self._held(0, t)
        a = self._starts[i]
        b = self._held(i, t)
        e = ease((t - self.keys[i].t) / MOVE_SECONDS)
        return tuple(a[j] + (b[j] - a[j]) * e for j in range(3))  # type: ignore[return-value]

    def at(self, t: float) -> tuple[float, float, float]:
        i = max(j for j, k in enumerate(self.keys) if k.t <= t) if t >= 0 else 0
        return self._eval_segment(i, t)


def view_box(img_w: int, img_h: int, cam: tuple[float, float, float], aspect: float) -> tuple[float, float, float, float]:
    """Camera (cx, cy, zoom) -> crop box (x0, y0, w, h) inside the image, kept within bounds."""
    cx, cy, zoom = cam
    base_w = min(img_w, img_h * aspect)
    w = base_w / max(zoom, 1.0)
    h = w / aspect
    x0 = min(max(cx * img_w - w / 2, 0), img_w - w)
    y0 = min(max(cy * img_h - h / 2, 0), img_h - h)
    return x0, y0, w, h


def render_view(img: Image.Image, box: tuple[float, float, float, float], size: tuple[int, int]) -> Image.Image:
    x0, y0, w, h = box
    a, e = w / size[0], h / size[1]
    resample = Image.BICUBIC if a < 1.2 else Image.BILINEAR
    return img.transform(size, Image.AFFINE, (a, 0, x0, 0, e, y0), resample=resample)


def _star(size: int) -> Image.Image:
    s = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(s)
    c = size / 2
    pts = []
    for k in range(8):
        r = c if k % 2 == 0 else c * 0.32
        ang = math.pi / 4 * k - math.pi / 2
        pts.append((c + r * math.cos(ang), c + r * math.sin(ang)))
    d.polygon(pts, fill=(255, 240, 150, 255))
    d.ellipse((c - c * 0.18, c - c * 0.18, c + c * 0.18, c + c * 0.18), fill=(255, 255, 255, 255))
    return s


class EpisodeRenderer:
    def __init__(self, ep: Episode, image_for_scene: Callable[[Scene], Image.Image],
                 width: int, height: int, fps: int, transition: float = 0.6, subtitles: bool = True,
                 motion: dict | None = None):
        self.ep, self.w, self.h, self.fps = ep, width, height, fps
        self.aspect = width / height
        self.transition = transition
        self.subtitles = subtitles
        self.images = {s.id: image_for_scene(s) for s in ep.scenes}
        self.motion = motion or {}  # scene id -> MotionClip (AI moving shot, same size as the scene picture)
        self.cams = {s.id: SceneCamera(s) for s in ep.scenes}
        self.star = _star(int(90 * width / 1920))
        self.total = ep.duration
        vertical = height > width
        # camera zooms are written for 16:9; a 9:16 frame is already a tight crop, so zoom out
        self.zoom_scale = 0.6 if vertical else 1.0
        self.caption_w, self.caption_wrap = (int(width * 1.45), 24) if vertical else (width, 44)
        self.caption_y = 0.16 if vertical else 0.05

    # ----------------------------------------------------------------- pieces
    def _scene_frame(self, scene: Scene, t: float) -> Image.Image:
        local = t - scene.start
        cx, cy, z = self.cams[scene.id].at(local)
        cam = (cx, cy, max(1.0, z * self.zoom_scale))
        img = self.images[scene.id]
        clip = self.motion.get(scene.id)
        if clip is not None and local >= clip.spec.start:
            img = clip.frame_at(local - clip.spec.start)
        x0, y0, w, h = view_box(img.width, img.height, cam, self.aspect)
        for ln in scene.lines:
            if ln.effect == "shake" and 0 <= t - ln.start < 0.6:
                k = t - ln.start
                amp = w * 0.012 * (1 - k / 0.6)
                x0 = min(max(x0 + amp * math.sin(k * 70), 0), img.width - w)
                y0 = min(max(y0 + amp * math.cos(k * 55), 0), img.height - h)
        return render_view(img, (x0, y0, w, h), (self.w, self.h))

    def _scene_at(self, t: float) -> int:
        for i, s in enumerate(self.ep.scenes):
            if t < s.start + s.duration:
                return i
        return len(self.ep.scenes) - 1

    def _current_line(self, t: float) -> Line | None:
        for ln in self.ep.all_lines():
            if ln.start - 0.05 <= t < ln.start + ln.duration + 0.25:
                return ln
        return None

    def _sparkles(self, frame: Image.Image, t: float) -> None:
        for ln in self.ep.all_lines():
            if ln.effect != "sparkle":
                continue
            k = t - (ln.start + ln.duration * 0.6)
            if not 0 <= k < 1.3:
                continue
            rng = np.random.default_rng(int(ln.start * 1000))
            for _ in range(14):
                px, py = rng.uniform(0.08, 0.92) * self.w, rng.uniform(0.08, 0.6) * self.h
                delay = rng.uniform(0, 0.5)
                life = (k - delay) / 0.8
                if not 0 <= life < 1:
                    continue
                scale = math.sin(math.pi * life) * rng.uniform(0.5, 1.1)
                if scale <= 0.05:
                    continue
                size = max(4, int(self.star.width * scale))
                st = self.star.resize((size, size), Image.BILINEAR).rotate(life * 90)
                frame.alpha_composite(st, (int(px - size / 2), int(py - size / 2 - life * 30)))

    def frame(self, t: float) -> Image.Image:
        i = self._scene_at(t)
        scene = self.ep.scenes[i]
        img = self._scene_frame(scene, t)
        half = self.transition / 2
        if self.transition > 0:
            end = scene.start + scene.duration
            if i + 1 < len(self.ep.scenes) and t > end - half:
                nxt = self._scene_frame(self.ep.scenes[i + 1], t)
                img = Image.blend(img, nxt, ease((t - (end - half)) / self.transition))
            elif i > 0 and t < scene.start + half:
                prev = self._scene_frame(self.ep.scenes[i - 1], t)
                img = Image.blend(prev, img, ease((t - (scene.start - half)) / self.transition))
        # fade in from / out to black
        fade = min(1.0, t / 0.6, max(0.0, (self.total - t) / 1.0))
        if fade < 1:
            img = Image.blend(Image.new("RGB", img.size), img, fade)
        frame = img.convert("RGBA")
        self._sparkles(frame, t)
        if self.subtitles:
            ln = self._current_line(t)
            if ln:
                cap = caption_image(ln.speaker, ln.text, self.caption_w, self.caption_wrap)
                frame.alpha_composite(cap, ((self.w - cap.width) // 2,
                                            self.h - cap.height - int(self.h * self.caption_y)))
        return frame.convert("RGB")

    # ----------------------------------------------------------------- output
    def render(self, out_path: Path, audio_path: Path | None, crf: int = 20, preset: str = "medium",
               max_seconds: float | None = None) -> Path:
        duration = min(self.total, max_seconds) if max_seconds else self.total
        n_frames = int(duration * self.fps)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{self.w}x{self.h}", "-r", str(self.fps), "-i", "-"]
        if audio_path:
            cmd += ["-i", str(audio_path)]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart"]
        if audio_path:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-t", f"{duration:.3f}", str(out_path)]
        log.info("Rendering %d frames (%dx%d @ %d fps) -> %s", n_frames, self.w, self.h, self.fps, out_path)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for f in range(n_frames):
                proc.stdin.write(self.frame(f / self.fps).tobytes())  # type: ignore[union-attr]
                if f and f % (self.fps * 15) == 0:
                    log.info("  %5.1f / %.1f s", f / self.fps, duration)
        finally:
            proc.stdin.close()  # type: ignore[union-attr]
            proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed with code {proc.returncode}")
        return out_path
