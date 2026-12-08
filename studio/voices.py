"""Character voices and narration with Piper TTS (free, offline, runs fast on CPU).

Each character's voice (model, speaker, speed, pitch) is defined in characters.yaml.
Piper has no child voices, so we raise the pitch (and formants) with FFmpeg to get a
believable 6-year-old sound. Clips are cached by a hash of text + voice settings.
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import wave
from pathlib import Path

import numpy as np

from .config import load_characters, load_settings
from .models import Episode

log = logging.getLogger(__name__)
_VOICES: dict[str, object] = {}


def voice_model_path(models_dir: Path, name: str) -> Path:
    for p in (models_dir / "piper" / name / f"{name}.onnx", models_dir / "piper" / f"{name}.onnx"):
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Piper voice '{name}' not found in {models_dir / 'piper'}. Run: python scripts/download_models.py")


def _load_voice(path: Path):
    key = str(path)
    if key not in _VOICES:
        try:
            from piper_tts import PiperVoice
        except ImportError:  # piper-tts < 1.4 used the module name "piper"
            from piper import PiperVoice
        _VOICES[key] = PiperVoice.load(str(path))
    return _VOICES[key]


def _synthesize_raw(text: str, voice_cfg: dict, models_dir: Path, out_wav: Path) -> None:
    try:
        from piper_tts import SynthesisConfig
    except ImportError:
        from piper import SynthesisConfig
    voice = _load_voice(voice_model_path(models_dir, voice_cfg["model"]))
    cfg = SynthesisConfig(speaker_id=voice_cfg.get("speaker_id"), length_scale=voice_cfg.get("length_scale", 1.0),
                          noise_scale=0.6, noise_w_scale=0.8)
    with wave.open(str(out_wav), "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=cfg)


def _pitch_shift(src: Path, dst: Path, semitones: float, sample_rate: int) -> None:
    """Raise pitch without changing speed: resample faster, then stretch time back."""
    with wave.open(str(src)) as w:
        sr = w.getframerate()
    k = 2 ** (semitones / 12.0)
    filt = (f"asetrate={sr * k:.0f},aresample={sample_rate},atempo={1 / k:.5f}," if abs(semitones) > 0.01
            else f"aresample={sample_rate},")
    filt += "silenceremove=start_periods=1:start_threshold=-50dB,areverse," \
            "silenceremove=start_periods=1:start_threshold=-50dB,areverse,loudnorm=I=-18:TP=-2:LRA=7"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", filt,
                    "-ar", str(sample_rate), "-ac", "1", str(dst)], check=True)


def wav_duration(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / float(w.getframerate())


def generate_line(text: str, speaker: str, out_dir: Path) -> Path:
    """Generate one dialogue clip and return its path (cached)."""
    settings = load_settings()
    sr = settings.audio.get("sample_rate", 48000)
    chars = load_characters()["characters"]
    if speaker not in chars:
        raise KeyError(f"Unknown speaker '{speaker}' - add it to characters.yaml")
    vcfg = chars[speaker]["voice"]
    digest = hashlib.sha1(json.dumps([text, vcfg, sr], sort_keys=True).encode()).hexdigest()[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{speaker}_{digest}.wav"
    if final.exists():
        return final
    raw = out_dir / f"raw_{speaker}_{digest}.wav"
    try:
        _synthesize_raw(text, vcfg, settings.models_dir, raw)
    except (ImportError, FileNotFoundError) as exc:
        log.warning("Piper unavailable (%s) - writing a silent placeholder for: %s", exc, text)
        _silence(raw, max(1.2, len(text.split()) * 0.38), 22050)
    _pitch_shift(raw, final, float(vcfg.get("pitch_semitones", 0.0)), sr)
    raw.unlink(missing_ok=True)
    return final


def _silence(path: Path, seconds: float, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.zeros(int(seconds * sr), np.int16).tobytes())


def generate_episode_voices(ep: Episode, cache_dir: Path) -> None:
    """Fill in audio_path and duration on every line of the episode."""
    for scene in ep.scenes:
        for ln in scene.lines:
            ln.audio_path = generate_line(ln.text, ln.speaker, cache_dir)
            ln.duration = wav_duration(ln.audio_path)
            log.info("  voice %-8s %.2fs  %s", ln.speaker, ln.duration, ln.text[:60])


def compute_timeline(ep: Episode, line_gap: float, scene_tail: float, scene_head: float = 0.6) -> None:
    """Place every line and scene on the episode timeline (seconds)."""
    t = 0.0
    for scene in ep.scenes:
        scene.start = t
        cursor = t + scene_head
        for ln in scene.lines:
            ln.start = cursor
            cursor += ln.duration + line_gap
        scene.duration = max(3.0, cursor - line_gap + scene_tail - t)
        t += scene.duration
