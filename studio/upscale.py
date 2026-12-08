"""Image upscaling: Real-ESRGAN (anime model) through `spandrel` + PyTorch, Lanczos fallback.

Real-ESRGAN makes small storyboard panels sharp enough for 1080p video. It runs on CPU
(about 20 s per 555x308 panel on 4 cores) or much faster on an NVIDIA GPU.
If torch/spandrel or the weights are missing we fall back to plain Lanczos resizing.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)
_MODEL = None
_MODEL_FAILED = False


def _load(weights: Path):
    global _MODEL, _MODEL_FAILED
    if _MODEL is not None or _MODEL_FAILED:
        return _MODEL
    try:
        import torch  # noqa: F401
        from spandrel import ModelLoader

        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found - run: python scripts/download_models.py")
        model = ModelLoader().load_from_file(str(weights)).eval()
        try:
            import torch
            if torch.cuda.is_available():
                model = model.cuda()
        except Exception:  # pragma: no cover
            pass
        _MODEL = model
        log.info("Real-ESRGAN loaded (%s)", weights.name)
    except Exception as exc:  # torch not installed, weights missing, ...
        _MODEL_FAILED = True
        log.warning("Real-ESRGAN unavailable, using Lanczos upscaling instead: %s", exc)
    return _MODEL


def upscale(img: Image.Image, factor: int, weights: Path, use_ai: bool = True) -> Image.Image:
    img = img.convert("RGB")
    model = _load(weights) if use_ai else None
    if model is None:
        return img.resize((img.width * factor, img.height * factor), Image.LANCZOS)

    import torch

    arr = np.array(img, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    x = x.to(model.device)
    with torch.no_grad():
        y = model(x)
    out = (y[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    res = Image.fromarray(out)
    target = (img.width * factor, img.height * factor)
    return res if res.size == target else res.resize(target, Image.LANCZOS)
