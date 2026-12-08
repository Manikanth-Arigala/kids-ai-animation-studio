"""ComfyUI client: generate NEW scene illustrations that keep Leo and Mia on-model.

Used from Episode 2 onwards (Episode 1 uses the master storyboard panels directly).
Consistency recipe (see docs/ARCHITECTURE.md for details):
  1. SDXL checkpoint + the fixed style prompt from characters.yaml
  2. IP-Adapter Plus fed with the character reference crops from the storyboard
  3. (recommended once we have ~20 good images per character) a character LoRA per child
  4. fixed seed per scene so a re-render gives the same picture

Requirements on your PC: ComfyUI running (python main.py --listen), custom node pack
"ComfyUI_IPAdapter_plus", and the model files named in config/settings.yaml.
This module talks to ComfyUI's HTTP API only, so ComfyUI can also run on a rented GPU.
"""
from __future__ import annotations

import json
import logging
import random
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from .config import load_characters, load_settings

log = logging.getLogger(__name__)


class ComfyUI:
    def __init__(self, host: str | None = None):
        self.cfg = load_settings().section("comfyui")
        self.host = (host or self.cfg["host"]).rstrip("/")
        self.client_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ http
    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(f"{self.host}{path}", timeout=30) as r:
            return json.loads(r.read())

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(f"{self.host}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def available(self) -> bool:
        try:
            self._get("/system_stats")
            return True
        except Exception:
            return False

    def upload_image(self, path: Path) -> str:
        """Upload a PNG/JPG to ComfyUI's input folder and return the name to use in LoadImage."""
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{path.name}\"\r\n"
                f"Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + \
               f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.host}/upload/image", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["name"]

    # -------------------------------------------------------------- workflow
    def build_workflow(self, prompt: str, negative: str, reference_names: list[str], seed: int,
                       ip_weight: float = 0.75) -> dict:
        """SDXL + IP-Adapter Plus (ComfyUI API format). Several references are batched together."""
        c = self.cfg
        wf: dict[str, dict] = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": c["checkpoint"]}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["1", 1]}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": c["width"], "height": c["height"], "batch_size": 1}},
            "10": {"class_type": "IPAdapterUnifiedLoader", "inputs": {"model": ["1", 0], "preset": "PLUS (high strength)"}},
        }
        # load + batch reference images
        img_node = None
        for i, name in enumerate(reference_names):
            nid = str(20 + i)
            wf[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
            if img_node is None:
                img_node = [nid, 0]
            else:
                bid = str(40 + i)
                wf[bid] = {"class_type": "ImageBatch", "inputs": {"image1": img_node, "image2": [nid, 0]}}
                img_node = [bid, 0]
        model_out = ["1", 0]
        if img_node is not None:
            wf["11"] = {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": ["10", 0], "ipadapter": ["10", 1], "image": img_node, "weight": ip_weight,
                "weight_type": "style and composition", "combine_embeds": "average",
                "start_at": 0.0, "end_at": 0.85, "embeds_scaling": "V only"}}
            model_out = ["11", 0]
        wf["5"] = {"class_type": "KSampler", "inputs": {
            "model": model_out, "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": seed, "steps": c["steps"], "cfg": c["cfg"], "sampler_name": "dpmpp_2m",
            "scheduler": "karras", "denoise": 1.0}}
        wf["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
        wf["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "kids_studio"}}
        return wf

    def scene_prompt(self, scene_description: str, characters: list[str]) -> tuple[str, str]:
        bible = load_characters()
        style = bible["style"]
        looks = "; ".join(f"{bible['characters'][c]['name']}: {bible['characters'][c]['appearance']}"
                          for c in characters if c in bible["characters"])
        return f"{style['prompt']}. {scene_description}. Characters - {looks}", style["negative_prompt"]

    # ------------------------------------------------------------------- run
    def run_workflow(self, workflow: dict, timeout: float = 600) -> list[tuple[str, bytes]]:
        """Queue an API-format workflow, wait for it, and return every output file as (filename, bytes)."""
        prompt_id = self._post("/prompt", {"prompt": workflow, "client_id": self.client_id})["prompt_id"]
        t0 = time.time()
        while time.time() - t0 < timeout:
            hist = self._get(f"/history/{prompt_id}")
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    errors = [m[1] for m in status.get("messages", []) if m and m[0] == "execution_error"]
                    detail = "; ".join(f"{e.get('node_type')}: {e.get('exception_message', '').strip()}" for e in errors)
                    raise RuntimeError(f"ComfyUI workflow failed - {detail or json.dumps(status)[:500]}")
                files = []
                for node in entry.get("outputs", {}).values():
                    for key in ("images", "videos", "gifs", "video"):
                        for item in node.get(key, []) or []:
                            if not isinstance(item, dict) or "filename" not in item:
                                continue
                            q = urllib.parse.urlencode({"filename": item["filename"],
                                                        "subfolder": item.get("subfolder", ""),
                                                        "type": item.get("type", "output")})
                            with urllib.request.urlopen(f"{self.host}/view?{q}", timeout=300) as r:
                                files.append((item["filename"], r.read()))
                if files:
                    return files
                raise RuntimeError("ComfyUI finished but returned no output files")
            time.sleep(3)
        raise TimeoutError(f"ComfyUI did not finish within {timeout}s")

    def generate(self, scene_description: str, characters: list[str], reference_images: list[Path],
                 out_path: Path, seed: int | None = None, timeout: float = 600) -> Path:
        names = [self.upload_image(p) for p in reference_images]
        pos, neg = self.scene_prompt(scene_description, characters)
        seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        files = self.run_workflow(self.build_workflow(pos, neg, names, seed), timeout)
        out_path.write_bytes(files[0][1])
        log.info("ComfyUI image saved: %s (seed %d)", out_path, seed)
        return out_path
