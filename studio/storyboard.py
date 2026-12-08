"""Storyboard handling: split the master storyboard into panels, clean and upscale them,
and export character reference images + a character sheet.

The master storyboard is the visual "source of truth" for Leo and Mia. For Episode 1 its panels
are used directly as the scene illustrations. For later episodes the reference crops exported
here feed ComfyUI (IP-Adapter / LoRA training) so newly generated scenes match the same designs.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import load_characters, load_settings, project_path
from .upscale import upscale

log = logging.getLogger(__name__)
UPSCALE = 4


def detect_panels(img: Image.Image, white: int = 235, min_fill: float = 0.9) -> list[tuple[int, int, int, int]]:
    """Find panels separated by white gutters. Returns boxes left-to-right, top-to-bottom."""
    a = np.asarray(img.convert("RGB")).astype(int)
    is_white = a.min(axis=2) > white

    def spans(profile: np.ndarray, size: int) -> list[tuple[int, int]]:
        gutter = profile > min_fill
        out, start = [], None
        for i in range(size):
            if not gutter[i] and start is None:
                start = i
            if gutter[i] and start is not None:
                out.append((start, i))
                start = None
        if start is not None:
            out.append((start, size))
        return [s for s in out if s[1] - s[0] > size * 0.1]

    cols = spans(is_white.mean(axis=0), a.shape[1])
    rows = spans(is_white.mean(axis=1), a.shape[0])
    return [(x0, y0, x1, y1) for (y0, y1) in rows for (x0, x1) in cols]


def remove_timecode_badge(panel: Image.Image) -> Image.Image:
    """Storyboard panels carry a dark '0:15 - 0:35' badge in the top-left corner. Paint it out."""
    import cv2

    a = np.asarray(panel.convert("RGB"))
    region = a[10:36, 10:130]
    if (region.max(axis=2) < 110).mean() < 0.35:  # no badge here
        return panel
    mask = np.zeros(a.shape[:2], np.uint8)
    mask[4:44, 4:144] = 255
    out = cv2.inpaint(cv2.cvtColor(a, cv2.COLOR_RGB2BGR), mask, 9, cv2.INPAINT_TELEA)
    out = cv2.GaussianBlur(out, (0, 0), 1.2) * (mask[..., None] / 255.0) + out * (1 - mask[..., None] / 255.0)
    return Image.fromarray(cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB))


class Storyboard:
    def __init__(self, path: str | Path):
        self.settings = load_settings()
        self.path = project_path(path)
        self.image = Image.open(self.path).convert("RGB")
        self.boxes = detect_panels(self.image)
        if len(self.boxes) < 2:
            raise ValueError(f"Could not find panels in {self.path}")
        self.cache = self.settings.cache_dir / "storyboard" / self.path.stem
        self.cache.mkdir(parents=True, exist_ok=True)
        up = self.settings.section("upscale")
        self.weights = self.settings.models_dir / up.get("model_file", "RealESRGAN_x4plus_anime_6B.pth")
        self.use_ai = bool(up.get("enabled", True))
        log.info("Storyboard %s: %d panels", self.path.name, len(self.boxes))

    def raw_panel(self, n: int) -> Image.Image:
        """Panel n (1-based), original resolution, badge removed."""
        return remove_timecode_badge(self.image.crop(self.boxes[n - 1]))

    def panel(self, n: int) -> Image.Image:
        """Panel n cleaned and upscaled 4x (cached on disk)."""
        f = self.cache / f"panel_{n:02d}_x{UPSCALE}.png"
        if f.exists():
            return Image.open(f).convert("RGB")
        log.info("Upscaling panel %d ...", n)
        img = upscale(self.raw_panel(n), UPSCALE, self.weights, self.use_ai)
        img.save(f)
        return img

    # ---------------------------------------------------------- characters
    def export_character_refs(self, out_dir: Path) -> dict[str, list[Path]]:
        """Crop every reference image listed in characters.yaml and build a character sheet."""
        out_dir.mkdir(parents=True, exist_ok=True)
        chars = load_characters()["characters"]
        result: dict[str, list[Path]] = {}
        for key, c in chars.items():
            for ref in c.get("reference_images", []):
                p = self.panel(ref["panel"])
                l, t, r, b = (v * UPSCALE for v in ref["box"])
                crop = p.crop((max(0, l), max(0, t), min(p.width, r), min(p.height, b)))
                f = out_dir / f"{ref['name']}.png"
                crop.save(f)
                result.setdefault(key, []).append(f)
        self._character_sheet(result, chars, out_dir / "character_sheet.png")
        return result

    @staticmethod
    def _character_sheet(refs: dict[str, list[Path]], chars: dict, out: Path) -> None:
        font_b = _font(54, bold=True)
        font = _font(26)
        rows = [k for k in refs if refs[k]]
        cell_h, pad = 620, 40
        sheet = Image.new("RGB", (2400, 140 + len(rows) * (cell_h + 220)), (250, 247, 240))
        d = ImageDraw.Draw(sheet)
        d.text((pad, 40), "KIDS AI ANIMATION STUDIO - Character Sheet", font=font_b, fill=(40, 40, 60))
        y = 140
        for key in rows:
            c = chars[key]
            d.text((pad, y), f"{c['name']}  (age {c.get('age', '?')})", font=font_b, fill=(60, 50, 90))
            x = pad
            for f in refs[key]:
                im = Image.open(f)
                im = im.resize((int(im.width * cell_h / im.height), cell_h), Image.LANCZOS)
                if x + im.width > sheet.width - pad:
                    break
                sheet.paste(im, (x, y + 80))
                x += im.width + 24
            sx = pad
            for name, hexcol in c.get("palette", {}).items():
                d.rounded_rectangle((sx, y + cell_h + 100, sx + 60, y + cell_h + 160), 12, fill=hexcol)
                d.text((sx + 70, y + cell_h + 115), name, font=font, fill=(60, 60, 60))
                sx += 230
            y += cell_h + 220
        sheet.save(out)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = (["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"] if bold
             else ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default(size)
