"""Subtitles: SRT file for YouTube + styled caption images burned into the video."""
from __future__ import annotations

import textwrap
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

from .models import Episode, Line
from .storyboard import _font

SPEAKER_COLOURS = {
    "leo": (33, 102, 204),
    "mia": (126, 87, 194),
    "narrator": (90, 90, 100),
}


def _ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def caption_text(ln: Line, width: int = 42) -> str:
    return "\n".join(textwrap.wrap(ln.text, width=width)[:3])


def write_srt(ep: Episode, path: Path, with_names: bool = True) -> Path:
    blocks = []
    for i, ln in enumerate(ep.all_lines(), start=1):
        name = "" if (not with_names or ln.speaker == "narrator") else f"{ln.speaker.title()}: "
        blocks.append(f"{i}\n{_ts(ln.start)} --> {_ts(ln.start + ln.duration + 0.2)}\n{name}{caption_text(ln)}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


@lru_cache(maxsize=256)
def caption_image(speaker: str, text: str, video_w: int, wrap: int = 44) -> Image.Image:
    """Kid-friendly caption: white rounded box, coloured name tag, big readable text."""
    scale = video_w / 1920
    font = _font(int(46 * scale), bold=True)
    tag_font = _font(int(32 * scale), bold=True)
    lines = textwrap.wrap(text, width=wrap)[:4]
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    line_h = int(58 * scale)
    text_w = max(probe.textlength(t, font=font) for t in lines)
    pad_x, pad_y = int(36 * scale), int(22 * scale)
    box_w = int(text_w + 2 * pad_x)
    box_h = int(len(lines) * line_h + 2 * pad_y)
    tag_h = int(48 * scale) if speaker != "narrator" else 0
    img = Image.new("RGBA", (box_w + 8, box_h + tag_h // 2 + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    top = tag_h // 2
    d.rounded_rectangle((4, top + 6, box_w + 4, top + box_h + 6), int(28 * scale), fill=(0, 0, 0, 60))  # shadow
    d.rounded_rectangle((0, top, box_w, top + box_h), int(28 * scale), fill=(255, 255, 255, 235))
    colour = SPEAKER_COLOURS.get(speaker, (60, 60, 60))
    for i, t in enumerate(lines):
        tw = d.textlength(t, font=font)
        d.text(((box_w - tw) / 2, top + pad_y + i * line_h), t, font=font, fill=(35, 35, 50))
    if tag_h:
        name = speaker.title()
        nw = d.textlength(name, font=tag_font) + int(40 * scale)
        d.rounded_rectangle((int(30 * scale), 0, int(30 * scale + nw), tag_h), tag_h // 2, fill=colour + (255,))
        d.text((int(50 * scale), int(6 * scale)), name, font=tag_font, fill=(255, 255, 255))
    return img
