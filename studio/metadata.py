"""YouTube title, description (with chapters), tags and thumbnail."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from .models import Episode
from .storyboard import _font

CHANNEL_NAMES = {"education": "Leo & Mia", "stories": "Kids Stories"}


def _mmss(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60}:{sec % 60:02d}"


def chapters(ep: Episode, min_len: float = 10.0) -> list[tuple[float, str]]:
    """YouTube chapters: first at 0:00, each at least 10 s long (short scenes are merged)."""
    out: list[tuple[float, str]] = []
    for s in ep.scenes:
        if not out:
            out.append((0.0, s.name))
        elif s.start - out[-1][0] < min_len:
            continue
        else:
            out.append((s.start, s.name))
    if len(out) > 1 and ep.duration - out[-1][0] < min_len:
        out.pop()
    return out


def youtube_metadata(ep: Episode) -> dict:
    show = CHANNEL_NAMES.get(ep.channel, "Kids")
    topics = ", ".join(ep.educational_topics)
    title = f"{ep.title} | {show} Episode {ep.episode_number} | Cartoon for Kids"
    if len(title) > 100:
        title = f"{ep.title} | {show} Ep {ep.episode_number}"
    chap = "\n".join(f"{_mmss(t)} {name}" for t, name in chapters(ep))
    description = (
        f"{ep.plot}\n\n"
        f"What children learn: {topics}.\n"
        f"Today's lesson: {ep.lesson}\n\n"
        f"Chapters:\n{chap}\n\n"
        f"Watch Leo and Mia every day for a new adventure in learning and friendship!\n"
        f"#kidslearning #cartoon #{''.join(w.capitalize() for w in show.split() if w.isalpha())}"
    )
    tags = list(dict.fromkeys(
        ep.educational_topics + [show, "kids cartoon", "learning for kids", "preschool", "kindergarten",
                                 "educational cartoon", "good manners", "friendship"]))
    return {
        "title": title,
        "description": description,
        "tags": tags,
        "category": "Education" if ep.channel == "education" else "Film & Animation",
        "made_for_kids": True,
        "language": "en",
        "privacy": "private",  # never published automatically - you approve first
    }


def write_metadata(ep: Episode, out_dir: Path) -> dict:
    meta = youtube_metadata(ep)
    (out_dir / "youtube.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "youtube.txt").write_text(
        f"TITLE\n{meta['title']}\n\nDESCRIPTION\n{meta['description']}\n\nTAGS\n{', '.join(meta['tags'])}\n",
        encoding="utf-8")
    return meta


def make_thumbnail(background: Image.Image, headline: str, out_path: Path, badge: str | None = None,
                   size: tuple[int, int] = (1280, 720)) -> Path:
    """Bright, high-contrast 1280x720 thumbnail with a big outlined headline."""
    bg = background.convert("RGB")
    scale = max(size[0] / bg.width, size[1] / bg.height)
    bg = bg.resize((int(bg.width * scale + 0.5), int(bg.height * scale + 0.5)), Image.LANCZOS)
    left, top = (bg.width - size[0]) // 2, (bg.height - size[1]) // 2
    thumb = bg.crop((left, top, left + size[0], top + size[1])).convert("RGBA")

    # soft dark gradient at the bottom so the text pops
    grad = Image.new("L", (1, size[1]))
    for y in range(size[1]):
        grad.putpixel((0, y), int(max(0, (y - size[1] * 0.55) / (size[1] * 0.45)) * 170))
    shade = Image.new("RGBA", size, (20, 10, 40, 0))
    shade.putalpha(grad.resize(size))
    thumb.alpha_composite(shade)

    d = ImageDraw.Draw(thumb)
    font = _font(118, bold=True)
    tw = d.textlength(headline, font=font)
    while tw > size[0] - 80 and font.size > 50:
        font = _font(font.size - 6, bold=True)
        tw = d.textlength(headline, font=font)
    x, y = (size[0] - tw) / 2, size[1] - font.size - 60
    glow = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).text((x, y), headline, font=font, fill=(0, 0, 0, 200), stroke_width=16, stroke_fill=(0, 0, 0, 200))
    thumb.alpha_composite(glow.filter(ImageFilter.GaussianBlur(8)))
    d.text((x, y), headline, font=font, fill=(255, 214, 0), stroke_width=9, stroke_fill=(40, 20, 80))
    if badge:
        bf = _font(52, bold=True)
        bw = d.textlength(badge, font=bf) + 50
        d.rounded_rectangle((30, 30, 30 + bw, 110), 40, fill=(233, 30, 99), outline=(255, 255, 255), width=5)
        d.text((55, 42), badge, font=bf, fill=(255, 255, 255))
    thumb.convert("RGB").save(out_path, quality=92)
    return out_path
