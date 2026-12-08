"""Download the free model files the studio needs into ./models

    python scripts/download_models.py           # voices + upscaler (~360 MB)
    python scripts/download_models.py --no-upscaler

Piper voices: MIT-licensed code; voices trained on public datasets (see each MODEL_CARD).
Real-ESRGAN anime upscaler: BSD-3-Clause.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

PIPER_VOICES = ["en-us-libritts-high", "en-us-lessac-medium"]
PIPER_URL = "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-{name}.tar.gz"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"


def fetch(url: str, dest: Path) -> None:
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def get_voice(name: str) -> None:
    target = MODELS / "piper" / name
    if (target / f"{name}.onnx").exists():
        print(f"Voice {name}: already present")
        return
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tgz = Path(tmp) / "voice.tar.gz"
        fetch(PIPER_URL.format(name=name), tgz)
        with tarfile.open(tgz) as tar:
            for m in tar.getmembers():
                if m.isfile() and Path(m.name).name in (f"{name}.onnx", f"{name}.onnx.json", "MODEL_CARD"):
                    src = tar.extractfile(m)
                    with open(target / Path(m.name).name, "wb") as out:
                        shutil.copyfileobj(src, out)
    print(f"Voice {name}: installed in {target}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-upscaler", action="store_true")
    a = ap.parse_args()
    for v in PIPER_VOICES:
        get_voice(v)
    if not a.no_upscaler:
        dest = MODELS / Path(UPSCALER_URL).name
        if dest.exists():
            print("Upscaler: already present")
        else:
            MODELS.mkdir(exist_ok=True)
            fetch(UPSCALER_URL, dest)
    print("All models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
