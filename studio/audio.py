"""Background music, sound effects and the final audio mix - all generated in code.

Everything here is synthesised with NumPy, so it is 100% original and royalty-free:
no downloads, no licences, no Content ID claims. Later you can drop your own music
files into assets/music/ (or plug in a local music model) and the mixer uses them instead.
"""
from __future__ import annotations

import logging
import wave
from pathlib import Path

import numpy as np

from .models import Episode

log = logging.getLogger(__name__)
SR = 48000


# --------------------------------------------------------------------------- helpers
def _t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * SR)) / SR


def _env(n: int, attack: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    return a * np.exp(-t / max(decay, 1e-4))


def _note(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _pluck(freq: float, seconds: float, decay: float = 0.35, bright: float = 0.35) -> np.ndarray:
    """Marimba / glockenspiel-like tone."""
    t = _t(seconds)
    s = np.sin(2 * np.pi * freq * t) + bright * np.sin(2 * np.pi * freq * 4.0 * t) * np.exp(-t / (decay * 0.25))
    return s * _env(len(t), 0.004, decay)


def _bell(freq: float, seconds: float, decay: float = 0.8) -> np.ndarray:
    t = _t(seconds)
    partials = [(1.0, 1.0), (2.0, 0.5), (2.76, 0.35), (5.4, 0.18), (8.93, 0.08)]
    s = sum(a * np.sin(2 * np.pi * freq * r * t) * np.exp(-t * r / (decay * 2)) for r, a in partials)
    return s * _env(len(t), 0.002, decay)


def _add(dst: np.ndarray, src: np.ndarray, at: float, gain: float = 1.0) -> None:
    i = int(at * SR)
    if i >= len(dst) or i < 0:
        return
    n = min(len(src), len(dst) - i)
    dst[i:i + n] += src[:n] * gain


def _norm(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = np.abs(x).max()
    return x * (peak / m) if m > 0 else x


# ------------------------------------------------------------------------- music
def generate_music(seconds: float, mood: str = "playful", seed: int = 7) -> np.ndarray:
    """Cheerful children's-TV loop: soft pad, bass, marimba melody and a light shaker."""
    rng = np.random.default_rng(seed)
    bpm = 108 if mood == "playful" else 76
    beat = 60.0 / bpm
    bar = 4 * beat
    # C - G - Am - F  /  F - G - C - C   (I V vi IV / IV V I I)
    progression = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60],
                   [53, 57, 60], [55, 59, 62], [60, 64, 67], [60, 64, 67]]
    pentatonic = [72, 74, 76, 79, 81, 84]
    loop_bars = 16
    loop = np.zeros(int(loop_bars * bar * SR) + SR)

    for b in range(loop_bars):
        chord = progression[b % len(progression)]
        t0 = b * bar
        # pad
        pad_t = _t(bar)
        pad = sum(np.sin(2 * np.pi * _note(n) * pad_t) + 0.2 * np.sin(2 * np.pi * _note(n) * 2 * pad_t) for n in chord)
        pad *= np.clip(pad_t / 0.25, 0, 1) * np.clip((bar - pad_t) / 0.25, 0, 1)
        _add(loop, pad, t0, 0.045)
        # bass on beats 1 and 3
        for k in (0, 2):
            f = _note(chord[0] - 24)
            bt = _t(beat * 1.6)
            bass = (np.sin(2 * np.pi * f * bt) + 0.3 * np.sin(4 * np.pi * f * bt)) * _env(len(bt), 0.01, 0.35)
            _add(loop, bass, t0 + k * beat, 0.32)
        # melody: 8th notes picked from chord tones + pentatonic, with rests
        phrase_seed = rng.integers(0, 1000) if b % 4 == 0 else None
        if phrase_seed is not None:
            prng = np.random.default_rng(int(phrase_seed))
        for step in range(8):
            if prng.random() < 0.32:
                continue
            pool = [n + 12 for n in chord] + pentatonic
            note = pool[prng.integers(0, len(pool))]
            _add(loop, _pluck(_note(note), beat * 1.5, decay=0.28), t0 + step * beat / 2, 0.16)
        # light kick + shaker
        for k in range(4):
            kt = _t(0.18)
            kick = np.sin(2 * np.pi * (110 * np.exp(-kt * 18) + 45) * kt) * _env(len(kt), 0.002, 0.07)
            if k in (0, 2):
                _add(loop, kick, t0 + k * beat, 0.35)
            noise = rng.standard_normal(int(0.06 * SR))
            noise = np.diff(noise, prepend=0) * _env(len(noise), 0.003, 0.02)
            _add(loop, noise, t0 + k * beat + beat / 2, 0.05)

    loop = loop[: int(loop_bars * bar * SR)]
    reps = int(np.ceil(seconds * SR / len(loop)))
    music = np.tile(loop, reps)[: int(seconds * SR)]
    fade = int(2.5 * SR)
    music[:int(0.5 * SR)] *= np.linspace(0, 1, int(0.5 * SR))
    music[-fade:] *= np.linspace(1, 0, fade)
    return _norm(music, 0.8)


# --------------------------------------------------------------------------- SFX
def sfx(name: str) -> np.ndarray:
    rng = np.random.default_rng(sum(name.encode()))
    if name == "chime":
        out = np.zeros(int(1.6 * SR))
        for i, n in enumerate([84, 88, 91, 96]):
            _add(out, _bell(_note(n), 1.2, 0.5), i * 0.11, 0.5)
        return _norm(out, 0.7)
    if name == "ding":
        return _norm(_bell(_note(88), 1.2, 0.45) + 0.6 * _bell(_note(95), 1.2, 0.3), 0.7)
    if name == "sparkle":
        out = np.zeros(int(1.2 * SR))
        for i in range(9):
            _add(out, _bell(_note(96 + rng.integers(-3, 8)), 0.5, 0.15), i * 0.06, 0.3)
        return _norm(out, 0.5)
    if name == "pop":
        t = _t(0.12)
        return _norm(np.sin(2 * np.pi * np.cumsum(900 * np.exp(-t * 25) + 180) / SR) * _env(len(t), 0.001, 0.04), 0.7)
    if name == "boing":
        t = _t(0.6)
        f = 180 + 260 * (1 - np.exp(-t * 6)) + 40 * np.sin(2 * np.pi * 12 * t) * np.exp(-t * 3)
        return _norm(np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(len(t), 0.005, 0.25), 0.6)
    if name == "school_bell":
        t = _t(1.6)
        tone = sum(a * np.sin(2 * np.pi * 1250 * r * t) for r, a in [(1, 1), (2.76, 0.4), (5.4, 0.2)])
        strike = 0.55 + 0.45 * (np.sin(2 * np.pi * 16 * t) > 0)
        env = np.clip(t / 0.01, 0, 1) * np.clip((1.3 - t) / 0.3, 0, 1)
        return _norm(tone * strike * env, 0.45)
    if name == "meow":
        t = _t(0.65)
        f0 = 520 + 320 * np.sin(np.pi * np.clip(t / 0.55, 0, 1)) ** 1.5
        phase = 2 * np.pi * np.cumsum(f0) / SR
        formant = 1100 + 900 * np.sin(np.pi * np.clip(t / 0.6, 0, 1))
        s = sum(np.exp(-((k * f0 - formant) / 450) ** 2) * np.sin(k * phase) / k ** 0.3 for k in range(1, 12))
        return _norm(s * _env(len(t), 0.04, 0.35), 0.5)
    raise KeyError(f"Unknown sound effect '{name}'")


# --------------------------------------------------------------------------- mix
def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getframerate() != SR:
            raise ValueError(f"{path} must be {SR} Hz")
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x.reshape(-1, w.getnchannels()).mean(axis=1)


def write_wav(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def mix_episode(ep: Episode, out_path: Path, music_volume: float = 0.16, sfx_volume: float = 0.55) -> Path:
    """Dialogue + SFX + ducked music -> one mono 48 kHz WAV."""
    total = ep.duration + 0.5
    n = int(total * SR)
    voice = np.zeros(n)
    effects = np.zeros(n)
    for scene in ep.scenes:
        if scene.sfx:
            _add(effects, sfx(scene.sfx), scene.start + 0.1)
        for ln in scene.lines:
            if ln.audio_path:
                _add(voice, _read_wav(ln.audio_path), ln.start)
            if ln.sfx:
                _add(effects, sfx(ln.sfx), max(0.0, ln.start - 0.05) if ln.sfx != "ding" else ln.start + ln.duration)
            if ln.effect == "sparkle":
                _add(effects, sfx("sparkle"), ln.start + ln.duration * 0.6, 0.7)

    music = generate_music(total, ep.music)
    # duck music under dialogue: smoothed voice envelope (50 ms blocks)
    block = int(0.05 * SR)
    env = np.abs(voice[: len(voice) // block * block]).reshape(-1, block).max(axis=1)
    env = np.convolve((env > 0.02).astype(float), np.ones(8) / 8, mode="same")
    env = np.repeat(env, block)
    env = np.pad(env, (0, n - len(env)))
    music *= music_volume * (1 - 0.5 * env)

    mix = voice * 0.95 + effects * sfx_volume + music
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)  # gentle limiter
    write_wav(out_path, mix)
    log.info("Audio mix written: %s (%.1fs)", out_path, total)
    return out_path
