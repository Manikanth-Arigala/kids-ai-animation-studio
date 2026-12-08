"""AI MOVING SHOTS - free, local image-to-video with Wan 2.2 (TI2V-5B) in ComfyUI.

How it keeps Leo and Mia on-model: every clip STARTS FROM the approved scene illustration
(a storyboard panel or an approved ComfyUI image). Wan only adds motion - walking, waving,
hair bouncing, leaves moving - so the characters' design comes from our picture, not from a
text prompt. Clips are cached, so each shot is generated once.

The clip is the same shape as the scene picture, so the renderer keeps working on top of it:
the 2.5D camera still follows the speaker, subtitles and effects still appear.

Scene options in the episode YAML:
    motion:
      prompt: "Leo walks towards the school, smiling, children walk in behind him"
      seconds: 5          # 1-5 s (Wan 2.2 5B makes up to 121 frames at 24 fps)
      loop: hold          # hold = freeze on the last frame | pingpong = play forwards then backwards
      start: 0.0          # seconds into the scene when the clip starts
      seed: 42            # optional, fixed seed = same clip every time
      clip: path/to.mp4   # optional: use a clip you made yourself instead of generating one

Needs on your PC: ComfyUI (recent version) + the three Wan 2.2 5B model files - see README.
Without ComfyUI the shot falls back to the normal 2.5D camera animation.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path

from PIL import Image

from .comfyui import ComfyUI
from .config import load_characters, load_settings, project_path
from .motion_spec import MotionSpec

log = logging.getLogger(__name__)

DEFAULT_NEGATIVE = (
    "static image, frozen, still frame, blurry, low quality, jpeg artifacts, distorted face, deformed, "
    "extra fingers, bad hands, extra limbs, fused fingers, morphing, flicker, text, subtitles, watermark, "
    "different character, changing outfit, changing hairstyle, walking backwards, crowded background"
)


def wan_length(seconds: float, fps: int) -> int:
    """Wan needs 4n+1 frames; the 5B model is trained for up to 121 (5 s at 24 fps)."""
    n = round(max(1.0, min(seconds, 5.0)) * fps / 4)
    return int(min(121, 4 * n + 1))


def build_wan22_i2v(image_name: str, prompt: str, negative: str, width: int, height: int, length: int,
                    seed: int, steps: int = 20, cfg: float = 5.0, shift: float = 8.0, fps: int = 24,
                    models: dict | None = None) -> dict:
    """ComfyUI API-format graph identical to the official 'Wan 2.2 5B TI2V' template, in image-to-video mode."""
    m = {"unet": "wan2.2_ti2v_5B_fp16.safetensors", "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
         "vae": "wan2.2_vae.safetensors", **(models or {})}
    return {
        "37": {"class_type": "UNETLoader", "inputs": {"unet_name": m["unet"], "weight_dtype": "default"}},
        "38": {"class_type": "CLIPLoader", "inputs": {"clip_name": m["clip"], "type": "wan", "device": "default"}},
        "39": {"class_type": "VAELoader", "inputs": {"vae_name": m["vae"]}},
        "56": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["38", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["38", 0]}},
        "48": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["37", 0], "shift": shift}},
        "55": {"class_type": "Wan22ImageToVideoLatent", "inputs": {
            "vae": ["39", 0], "start_image": ["56", 0], "width": width, "height": height,
            "length": length, "batch_size": 1}},
        "3": {"class_type": "KSampler", "inputs": {
            "model": ["48", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["55", 0],
            "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "uni_pc", "scheduler": "simple",
            "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["39", 0]}},
        "57": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": fps}},
        "58": {"class_type": "SaveVideo", "inputs": {"video": ["57", 0], "filename_prefix": "video/kids_studio",
                                                    "format": "auto", "codec": "auto"}},
    }


class MotionClip:
    """Frames of a generated (or supplied) clip, resized to the scene picture, loaded lazily from disk."""

    def __init__(self, video: Path, size: tuple[int, int], spec: MotionSpec, frames_dir: Path, fps: int = 24):
        self.spec, self.size, self.fps = spec, size, fps
        self.dir = frames_dir
        if not any(frames_dir.glob("f_*.jpg")):
            frames_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
                            "-vf", f"fps={fps},scale={size[0]}:{size[1]}:flags=lanczos",
                            "-q:v", "2", str(frames_dir / "f_%04d.jpg")], check=True)
        self.frames = sorted(frames_dir.glob("f_*.jpg"))
        if not self.frames:
            raise RuntimeError(f"No frames could be read from {video}")
        self._cache: OrderedDict[int, Image.Image] = OrderedDict()

    @property
    def duration(self) -> float:
        return len(self.frames) / self.fps

    def index_at(self, t: float) -> int:
        n = len(self.frames)
        i = max(0, int(t * self.fps))
        if self.spec.loop == "pingpong" and n > 1:
            period = 2 * n - 2
            i %= period
            return i if i < n else period - i
        return min(i, n - 1)

    def frame_at(self, t: float) -> Image.Image:
        i = self.index_at(t)
        if i not in self._cache:
            self._cache[i] = Image.open(self.frames[i]).convert("RGB")
            if len(self._cache) > 48:
                self._cache.popitem(last=False)
        self._cache.move_to_end(i)
        return self._cache[i]


class MotionGenerator:
    def __init__(self):
        self.settings = load_settings()
        self.cfg = self.settings.section("motion")
        self.cache = self.settings.cache_dir / "motion"
        self.cache.mkdir(parents=True, exist_ok=True)
        self._comfy: ComfyUI | None = None

    @property
    def comfy(self) -> ComfyUI:
        if self._comfy is None:
            self._comfy = ComfyUI()
        return self._comfy

    def _key(self, still: Path, spec: MotionSpec) -> str:
        cfg = {k: self.cfg.get(k) for k in ("width", "height", "fps", "steps", "cfg", "shift", "models")}
        raw = json.dumps([hashlib.sha1(still.read_bytes()).hexdigest(), spec.prompt, spec.seconds, spec.seed, cfg],
                         sort_keys=True)
        return hashlib.sha1(raw.encode()).hexdigest()[:14]

    def full_prompt(self, spec: MotionSpec, characters: list[str]) -> str:
        style = load_characters()["style"]["prompt"]
        return (f"{spec.prompt}. Smooth, gentle, natural character animation, characters keep exactly the same "
                f"faces, hair and clothes. Mostly static camera. {style}")

    def clip_for(self, scene_id: int, still_img: Image.Image, spec: MotionSpec, characters: list[str],
                 out_dir: Path) -> Path | None:
        """Return a video file for this shot: your own clip, a cached one, or a newly generated one."""
        if spec.clip:
            p = project_path(spec.clip)
            if not p.exists():
                raise FileNotFoundError(f"motion clip {p} not found")
            return p
        if not self.cfg.get("enabled", True):
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        w, h = int(self.cfg.get("width", 1280)), int(self.cfg.get("height", 704))
        with tempfile.TemporaryDirectory() as tmp:
            still = Path(tmp) / f"scene_{scene_id:02d}_start.png"
            _fit(still_img, (w, h)).save(still)
            key = self._key(still, spec)
            cached = self.cache / f"{key}.mp4"
            if not cached.exists():
                if not self.comfy.available():
                    log.warning("Scene %d: ComfyUI not running at %s - using camera animation instead",
                                scene_id, self.comfy.host)
                    return None
                fps = int(self.cfg.get("fps", 24))
                seed = spec.seed if spec.seed is not None else 1000 + scene_id
                wf = build_wan22_i2v(self.comfy.upload_image(still), self.full_prompt(spec, characters),
                                     self.cfg.get("negative_prompt", DEFAULT_NEGATIVE), w, h,
                                     wan_length(spec.seconds, fps), seed, int(self.cfg.get("steps", 20)),
                                     float(self.cfg.get("cfg", 5.0)), float(self.cfg.get("shift", 8.0)), fps,
                                     self.cfg.get("models"))
                log.info("Scene %d: generating a %.0fs Wan 2.2 clip (this can take several minutes) ...",
                         scene_id, spec.seconds)
                files = self.comfy.run_workflow(wf, timeout=float(self.cfg.get("timeout_seconds", 3600)))
                video = next((b for name, b in files if name.lower().endswith((".mp4", ".webm", ".mov"))), None)
                if video is None:
                    raise RuntimeError(f"Scene {scene_id}: ComfyUI returned no video file ({[n for n, _ in files]})")
                cached.write_bytes(video)
        dest = out_dir / f"scene_{scene_id:02d}.mp4"
        shutil.copy(cached, dest)
        return dest


def _fit(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Resize + centre-crop to exactly `size` (keeps the picture's composition)."""
    scale = max(size[0] / img.width, size[1] / img.height)
    r = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    left, top = (r.width - size[0]) // 2, (r.height - size[1]) // 2
    return r.crop((left, top, left + size[0], top + size[1]))
