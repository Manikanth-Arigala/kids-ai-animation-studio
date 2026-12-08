"""Production pipeline: episode script -> finished video folder ready for your review.

Steps (each one is recorded in the story memory so the dashboard can show progress):
  script -> memory -> characters -> illustrations -> voices -> subtitles -> music_sfx
  -> animation + assembly -> metadata -> thumbnail
Nothing is uploaded anywhere. The episode ends in status "ready_for_review".
"""
from __future__ import annotations

import copy
import json
import logging
import shutil
import time
from pathlib import Path

from PIL import Image, ImageDraw

from .animate import EpisodeRenderer
from .audio import mix_episode
from .comfyui import ComfyUI
from .config import load_settings, project_path
from .memory import StoryMemory
from .metadata import make_thumbnail, write_metadata
from .motion import MotionClip, MotionGenerator
from .models import Episode, Scene, load_episode
from .storyboard import Storyboard, _font
from .subtitles import write_srt
from .voices import compute_timeline, generate_episode_voices

log = logging.getLogger(__name__)


class Production:
    def __init__(self, episode_file: str | Path, preview: bool = False, use_motion: bool = True):
        self.settings = load_settings()
        self.ep: Episode = load_episode(episode_file)
        self.preview = preview
        self.use_motion = use_motion
        self.memory = StoryMemory(self.settings.database)
        self.out = self.settings.output_dir / self.ep.id
        self.out.mkdir(parents=True, exist_ok=True)
        self.storyboard = Storyboard(self.ep.storyboard) if self.ep.storyboard else None
        self.report: dict = {"episode": self.ep.id, "title": self.ep.title, "steps": {}}
        self.motion: dict[int, MotionClip] = {}

    # ----------------------------------------------------------------- helpers
    def _step(self, name: str, fn, *args, **kwargs):
        self.memory.set_step(self.ep.id, name, "running")
        t0 = time.time()
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            self.memory.set_step(self.ep.id, name, "failed", str(exc)[:500])
            self.memory.set_status(self.ep.id, "failed")
            raise
        took = round(time.time() - t0, 1)
        self.memory.set_step(self.ep.id, name, "done", f"{took}s")
        self.report["steps"][name] = took
        log.info("[%s] done in %.1fs", name, took)
        return result

    def scene_image(self, scene: Scene) -> Image.Image:
        if scene.panel and self.storyboard:
            return self.storyboard.panel(int(scene.panel))
        if scene.image and project_path(scene.image).exists():
            return Image.open(project_path(scene.image)).convert("RGB")
        return self._placeholder(scene)

    def _placeholder(self, scene: Scene) -> Image.Image:
        img = Image.new("RGB", (2220, 1240), (255, 243, 214))
        d = ImageDraw.Draw(img)
        d.text((120, 520), f"Scene {scene.id}: {scene.name}", font=_font(90, bold=True), fill=(90, 60, 120))
        d.text((120, 660), "(illustration not generated yet)", font=_font(50), fill=(120, 110, 130))
        return img

    # ------------------------------------------------------------------- steps
    def step_characters(self) -> dict:
        if not self.storyboard:
            return {}
        refs = self.storyboard.export_character_refs(self.out / "characters")
        return {k: [p.name for p in v] for k, v in refs.items()}

    def step_illustrations(self) -> list[str]:
        """Export one clean 16:9 still per scene (also what ComfyUI would produce for new episodes)."""
        d = self.out / "scenes"
        d.mkdir(exist_ok=True)
        comfy = None
        saved = []
        for s in self.ep.scenes:
            if not s.panel and not s.image and s.image_prompt:
                comfy = comfy or ComfyUI()
                if comfy.available():
                    target = d / f"scene_{s.id:02d}_generated.png"
                    refs = sorted((self.out / "characters").glob("*.png"))
                    refs = [r for r in refs if r.name != "character_sheet.png"][:4]
                    comfy.generate(s.image_prompt, self.ep.characters, refs, target, seed=1000 + s.id)
                    s.image = str(target)
                else:
                    log.warning("ComfyUI not reachable - scene %d uses a placeholder", s.id)
            img = self.scene_image(s)
            w = 1920
            h = int(w * img.height / img.width)
            f = d / f"scene_{s.id:02d}.jpg"
            img.resize((w, h), Image.LANCZOS).save(f, quality=93)
            saved.append(f.name)
        return saved

    def step_motion(self) -> dict:
        """AI moving shots (Wan 2.2 in ComfyUI) for scenes that have a `motion:` block."""
        shots = [s for s in self.ep.scenes if s.motion]
        if not shots:
            return {}
        gen = MotionGenerator()
        fps = int(self.settings.section("motion").get("fps", 24))
        result = {}
        for s in shots:
            still = self.scene_image(s)
            try:
                video = gen.clip_for(s.id, still, s.motion, self.ep.characters, self.out / "motion")
            except Exception as exc:  # one failed shot must not stop the episode
                log.error("Scene %d moving shot failed, using camera animation instead: %s", s.id, exc)
                result[s.id] = f"failed: {str(exc)[:200]}"
                continue
            if video is None:
                result[s.id] = "camera animation (no ComfyUI)"
                continue
            frames = self.settings.cache_dir / "motion_frames" / f"{video.stem}_{_digest(video)}_{still.width}"
            self.motion[s.id] = MotionClip(video, still.size, s.motion, frames, fps)
            result[s.id] = f"{video.name} ({self.motion[s.id].duration:.1f}s, {s.motion.loop})"
        return result

    def step_voices(self) -> int:
        cache = self.settings.cache_dir / "voices"
        generate_episode_voices(self.ep, cache)
        a = self.settings.audio
        compute_timeline(self.ep, a.get("line_gap_seconds", 0.35), a.get("scene_tail_seconds", 0.9))
        vdir = self.out / "voices"
        if vdir.exists():
            shutil.rmtree(vdir)
        vdir.mkdir()
        for s in self.ep.scenes:
            for i, ln in enumerate(s.lines):
                shutil.copy(ln.audio_path, vdir / f"scene{s.id:02d}_line{i + 1:02d}_{ln.speaker}.wav")
        return len(self.ep.all_lines())

    def step_render(self, ep: Episode, name: str, width: int, height: int, max_seconds: float | None) -> Path:
        v = self.settings.video
        a = self.settings.audio
        wav = self.out / f"{name}_audio.wav"
        mix_episode(ep, wav, a.get("music_volume", 0.16), a.get("sfx_volume", 0.55))
        fps = 12 if self.preview else v.get("fps", 24)
        renderer = EpisodeRenderer(ep, self.scene_image, width, height, fps,
                                   v.get("transition_seconds", 0.6), v.get("burn_subtitles", True), self.motion)
        out = self.out / f"{name}.mp4"
        renderer.render(out, wav, v.get("crf", 20), "veryfast" if self.preview else v.get("preset", "medium"),
                        max_seconds)
        return out

    def short_episode(self) -> Episode | None:
        """Vertical YouTube Short made from the scenes listed in short_scenes (re-timed)."""
        if not self.ep.short_scenes:
            return None
        short = copy.deepcopy(self.ep)
        short.scenes = [s for s in short.scenes if s.id in self.ep.short_scenes]
        offset = 0.0
        for s in short.scenes:
            shift = s.start - offset
            s.start -= shift
            for ln in s.lines:
                ln.start -= shift
            offset += s.duration
        return short

    # --------------------------------------------------------------------- run
    def run(self, max_seconds: float | None = None, make_short: bool = True) -> dict:
        ep = self.ep
        log.info("=== Producing %s: %s ===", ep.id, ep.title)
        self.memory.save_episode(ep, status="in_production")
        self._step("script", lambda: (self.out / "script.txt").write_text(
            f"{ep.title}\n\nPlot: {ep.plot}\nLesson: {ep.lesson}\n\n{ep.script_text()}", encoding="utf-8"))
        self._step("memory", lambda: self.memory.check_repetition(ep.title, ep.plot, ep.educational_topics,
                                                                  exclude_id=ep.id))
        self.report["characters"] = self._step("characters", self.step_characters)
        self._step("illustrations", self.step_illustrations)
        if self.use_motion:
            self.report["motion"] = self._step("motion", self.step_motion)
        self._step("voices", self.step_voices)
        self._step("subtitles", write_srt, ep, self.out / "subtitles.srt")
        v = self.settings.video
        w, h = (960, 540) if self.preview else (v.get("width", 1920), v.get("height", 1080))
        self.memory.set_step(ep.id, "music_sfx", "done", "mixed during render")
        video = self._step("animation", self.step_render, ep, "episode", w, h, max_seconds)
        self.memory.set_step(ep.id, "assembly", "done", video.name)

        short = self.short_episode() if make_short else None
        if short:
            sw, sh = (540, 960) if self.preview else (1080, 1920)
            # YouTube Shorts can be up to 3 minutes long
            self.report["short"] = self._step("short", self.step_render, short, "short", sw, sh, 180.0).name

        meta = self._step("metadata", write_metadata, ep, self.out)
        thumb_scene = next((s for s in ep.scenes if s.id == ep.thumbnail_scene), ep.scenes[len(ep.scenes) // 2])
        self._step("thumbnail", make_thumbnail, self.scene_image(thumb_scene),
                   (ep.thumbnail_text or ep.title).upper(), self.out / "thumbnail.jpg", f"EPISODE {ep.episode_number}")

        duration = min(ep.duration, max_seconds) if max_seconds else ep.duration
        self.memory.set_video(ep.id, str(video), duration)
        self.memory.set_status(ep.id, "ready_for_review")
        self.report.update({"video": str(video), "duration_seconds": round(duration, 1),
                            "youtube_title": meta["title"], "status": "ready_for_review"})
        (self.out / "production_report.json").write_text(json.dumps(self.report, indent=2), encoding="utf-8")
        log.info("=== Finished: %s (%.1fs) - waiting for your approval ===", video, duration)
        return self.report


def _digest(path: Path) -> str:
    import hashlib
    return hashlib.sha1(path.read_bytes()).hexdigest()[:8]
