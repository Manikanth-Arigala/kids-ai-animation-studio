"""Command line entry point.

    python -m studio.cli check                                   # what is installed / reachable
    python -m studio.cli produce episodes/ep001_alphabet_adventure.yaml [--preview] [--seconds 30]
    python -m studio.cli generate --channel education [--topic "numbers 1 to 5"]
    python -m studio.cli memory                                  # list remembered episodes
    python -m studio.cli similar "Leo learns colours" "plot text"
    python -m studio.cli approve ep001 [--reject] [--notes "..."]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import sys
import urllib.request

from .config import load_characters, load_settings


def _ok(flag: bool) -> str:
    return "OK     " if flag else "MISSING"


def cmd_check(_: argparse.Namespace) -> int:
    s = load_settings()
    print("KIDS AI ANIMATION STUDIO - environment check\n")
    print(f"[{_ok(bool(shutil.which('ffmpeg')))}] FFmpeg (required)")
    piper = importlib.util.find_spec("piper_tts") or importlib.util.find_spec("piper")
    print(f"[{_ok(bool(piper))}] Piper TTS python package (required for voices)")
    for key, c in load_characters()["characters"].items():
        model = c["voice"]["model"]
        found = any((s.models_dir / "piper").glob(f"**/{model}.onnx")) if (s.models_dir / "piper").exists() else False
        print(f"[{_ok(found)}] Piper voice for {key}: {model}")
    torch_ok = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("spandrel"))
    weights = (s.models_dir / s.section("upscale").get("model_file", "")).exists()
    print(f"[{_ok(torch_ok and weights)}] Real-ESRGAN upscaler (optional, falls back to Lanczos)")
    if torch_ok:
        import torch
        print(f"           GPU (CUDA): {'yes - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no (CPU only)'}")
    for name, host, path in (("Ollama", s.section("llm")["host"], "/api/tags"),
                             ("ComfyUI", s.section("comfyui")["host"], "/system_stats")):
        try:
            with urllib.request.urlopen(host + path, timeout=3) as r:
                ok = r.status == 200
        except Exception:
            ok = False
        print(f"[{_ok(ok)}] {name} at {host} (optional for Episode 1)")
        if name == "ComfyUI" and ok:
            models = s.section("motion").get("models", {})
            for folder, key in (("diffusion_models", "unet"), ("text_encoders", "clip"), ("vae", "vae")):
                try:
                    with urllib.request.urlopen(f"{host}/models/{folder}", timeout=5) as r:
                        present = models.get(key) in json.loads(r.read())
                except Exception:
                    present = False
                print(f"   [{_ok(present)}] Wan 2.2 moving shots: {folder}/{models.get(key)}")
    return 0


def cmd_produce(a: argparse.Namespace) -> int:
    from .pipeline import Production
    report = Production(a.episode, preview=a.preview, use_motion=not a.no_motion).run(max_seconds=a.seconds, make_short=not a.no_short)
    print(json.dumps(report, indent=2))
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    from .story_generator import StoryGenerator
    path = StoryGenerator().generate(a.channel, a.topic, scenes=a.scenes, minutes=a.minutes)
    print(f"New script: {path}\nReview it, then: python -m studio.cli produce {path}")
    return 0


def cmd_memory(_: argparse.Namespace) -> int:
    from .memory import StoryMemory
    for e in StoryMemory(load_settings().database).episodes():
        print(f"{e['id']:8} {e['status']:17} {e['channel']:10} {e['title']}  | topics: {', '.join(e['topics'])}")
    return 0


def cmd_similar(a: argparse.Namespace) -> int:
    from .memory import StoryMemory
    hits = StoryMemory(load_settings().database).check_repetition(a.title, a.plot, a.topics, threshold=a.threshold)
    print(json.dumps(hits, indent=2) if hits else "No similar episodes - this idea is fresh.")
    return 0


def cmd_approve(a: argparse.Namespace) -> int:
    from .memory import StoryMemory
    StoryMemory(load_settings().database).set_status(a.episode_id, "rejected" if a.reject else "approved", a.notes)
    print(f"{a.episode_id}: {'rejected' if a.reject else 'approved'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(prog="studio", description="KIDS AI ANIMATION STUDIO")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    pr = sub.add_parser("produce")
    pr.add_argument("episode")
    pr.add_argument("--preview", action="store_true", help="fast low-res render (960x540, 12 fps)")
    pr.add_argument("--seconds", type=float, help="only render the first N seconds")
    pr.add_argument("--no-short", action="store_true", help="skip the vertical YouTube Short")
    pr.add_argument("--no-motion", action="store_true", help="skip AI moving shots (use camera animation only)")
    pr.set_defaults(fn=cmd_produce)
    g = sub.add_parser("generate")
    g.add_argument("--channel", choices=["education", "stories"], default="education")
    g.add_argument("--topic")
    g.add_argument("--scenes", type=int, default=10)
    g.add_argument("--minutes", type=float, default=3.0)
    g.set_defaults(fn=cmd_generate)
    sub.add_parser("memory").set_defaults(fn=cmd_memory)
    si = sub.add_parser("similar")
    si.add_argument("title")
    si.add_argument("plot")
    si.add_argument("--topics", nargs="*")
    si.add_argument("--threshold", type=float, default=0.35)
    si.set_defaults(fn=cmd_similar)
    ap = sub.add_parser("approve")
    ap.add_argument("episode_id")
    ap.add_argument("--reject", action="store_true")
    ap.add_argument("--notes")
    ap.set_defaults(fn=cmd_approve)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
