# KIDS AI ANIMATION STUDIO

A Python, local-first, free-tools production pipeline for two kids' YouTube channels:
**Leo & Mia** (education) and **Kids Stories**.

**Step 1 (this version):** a working demo of *Episode 1 – Leo Meets Mia: The Alphabet Adventure*.
It produces the script, character references, scene illustrations, character voices, subtitles, music and SFX,
an animated 1080p episode (~2:50), a vertical YouTube Short, the YouTube title and description, and a thumbnail.
The episode is then saved for **your** approval. Nothing is uploaded.

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the analysis: architecture, free vs paid tools,
hardware needs, character consistency and the full episode pipeline.

---

## 1. Folder structure

```
kids-ai-animation-studio/
├── README.md                     ← you are here
├── requirements.txt              ← Python packages
├── pyproject.toml                ← project + pytest settings
├── config/
│   └── settings.yaml             ← resolution, audio levels, Ollama / ComfyUI settings
├── assets/
│   ├── reference/
│   │   └── leo_mia_storyboard.png ← MASTER character reference (your storyboard)
│   └── characters/
│       └── characters.yaml       ← CHARACTER BIBLE: looks, palette, voice of each character
├── episodes/
│   └── ep001_alphabet_adventure.yaml ← Episode 1 script: scenes, dialogue, camera, SFX
├── studio/                       ← the production engine
│   ├── config.py                 ← loads settings + character bible
│   ├── models.py                 ← Episode / Scene / Line data classes, YAML loader
│   ├── memory.py                 ← STORY MEMORY (SQLite) + repetition check
│   ├── story_generator.py        ← new scripts with Ollama (checks memory first)
│   ├── storyboard.py             ← splits/cleans storyboard, character refs + sheet
│   ├── upscale.py                ← Real-ESRGAN 4x upscaling (Lanczos fallback)
│   ├── comfyui.py                ← ComfyUI client: SDXL + IP-Adapter for new scenes
│   ├── motion.py                 ← AI moving shots: Wan 2.2 image-to-video in ComfyUI (free, local)
│   ├── motion_spec.py            ← the `motion:` block of a scene
│   ├── voices.py                 ← Piper TTS voices, child pitch, timeline
│   ├── audio.py                  ← original music + SFX synthesis, final mix
│   ├── subtitles.py              ← .srt + burned-in caption graphics
│   ├── animate.py                ← 2.5D camera animation renderer → FFmpeg
│   ├── metadata.py               ← YouTube title/description/chapters + thumbnail
│   ├── pipeline.py               ← runs every step, records status in memory
│   └── cli.py                    ← command line: check / produce / generate / approve
├── dashboard/
│   └── app.py                    ← Streamlit dashboard
├── scripts/
│   └── download_models.py        ← downloads Piper voices + upscaler (~360 MB)
├── tests/
│   └── test_pipeline_parts.py    ← fast unit tests
└── (created when you run it, not in git)
    ├── models/   cache/   data/story_memory.db
    └── output/ep001/  ← episode.mp4, short.mp4, thumbnail.jpg, subtitles.srt, scenes/, voices/, characters/ ...
```

## 2. Installation (Windows, macOS or Linux, in VS Code)

**Prerequisites**
1. **Python 3.10–3.13**: https://www.python.org/downloads/ (on Windows, tick "Add python.exe to PATH").
2. **FFmpeg**:
   - Windows: `winget install Gyan.FFmpeg`, then close and reopen VS Code.
   - macOS: `brew install ffmpeg`
   - Ubuntu: `sudo apt install ffmpeg`
   - Check it: `ffmpeg -version`
3. **Git**, and VS Code with the Python extension.

**Set up the project** (VS Code → Terminal → New Terminal):

```bash
git clone https://github.com/Manikanth-Arigala/kids-ai-animation-studio.git
cd kids-ai-animation-studio
git checkout claude/project-thread-jgv76h      # until the pull request is merged

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# NVIDIA GPU only (optional, faster upscaling): install CUDA PyTorch first from https://pytorch.org
pip install -r requirements.txt
python scripts/download_models.py
```

In VS Code, press `Ctrl+Shift+P` → "Python: Select Interpreter" → pick `.venv`.

## 3. Check your setup

```bash
python -m studio.cli check
```

FFmpeg, Piper and the three voices must show `OK`. Ollama and ComfyUI are **not needed for Episode 1**.
The check also tells you whether a CUDA GPU was found.

## 4. Produce Episode 1

```bash
# quick test: 960x540, 12 fps, first 30 seconds (about 1 minute)
python -m studio.cli produce episodes/ep001_alphabet_adventure.yaml --preview --seconds 30

# full episode: 1080p 24 fps + vertical Short (about 10-15 minutes on a 4-core CPU)
python -m studio.cli produce episodes/ep001_alphabet_adventure.yaml
```

The first run takes longer because it upscales the 9 storyboard panels (cached afterwards).
Results land in `output/ep001/`:

| File | What it is |
|---|---|
| `episode.mp4` | the finished episode, 1920x1080 |
| `short.mp4` | vertical 1080x1920 Short (scenes 6–9) |
| `script.txt` | full script |
| `characters/` | 8 character reference crops + `character_sheet.png` |
| `scenes/` | one clean illustration per scene |
| `voices/` | every dialogue clip (voice samples) |
| `subtitles.srt` | subtitles for YouTube |
| `youtube.txt` / `youtube.json` | title, description with chapters, tags |
| `thumbnail.jpg` | 1280x720 thumbnail |
| `production_report.json` | timing of every step |

## 5. Dashboard

```bash
streamlit run dashboard/app.py
```

This opens http://localhost:8501 with: Education Channel, Stories Channel, Script Generator, Character Library,
Scene Generator, Voice Generator, Video Production, Story History, Video Preview, and Export and Approval
(approve or reject each video).

## 6. Tests

```bash
pytest -q
```

## 7. Changing things

- **Dialogue or scenes**: edit `episodes/ep001_alphabet_adventure.yaml`, then produce again. Voice clips are cached, so only changed lines are re-recorded.
- **Camera**: each line has `focus: [x, y, zoom]` (0–1 across the picture; zoom 1 = whole picture).
- **Voices**: in `assets/characters/characters.yaml` change `speaker_id` (0–903 for `en-us-libritts-high`), `pitch_semitones` and `length_scale` (speed).
- **Music and SFX volume**: `config/settings.yaml` → `audio`.

## 8. AI moving shots (free, local: Wan 2.2 in ComfyUI)

Five Episode 1 scenes have a `motion:` block: Leo walking in, the hair tug, the A lesson, the fist pump, and the friends ending.
When ComfyUI is running, the pipeline turns each scene's picture into a 4–5 second clip in which the characters really move.
The clip *starts from our picture of Leo and Mia*, so they stay on-model. The camera, subtitles and sparkles still play on top.
If ComfyUI isn't running, or a shot fails, that scene simply uses the normal camera animation. The episode never breaks.

**Hardware:** NVIDIA GPU with **8 GB VRAM or more** (RTX 3060 / 4060 class), 16 GB RAM (32 GB is better), and about 17 GB of disk for the models.
A 5-second 1280x704 clip takes roughly 5–20 minutes on an 8 GB card. Clips are cached, so each shot is only generated once.
On a smaller GPU, set `motion.width: 960` and `motion.height: 544` in `config/settings.yaml`.

**Setup (once):**
1. Install ComfyUI: the Windows portable build or the desktop app from https://www.comfy.org, or `git clone https://github.com/comfyanonymous/ComfyUI` and then `pip install -r requirements.txt`. Use a 2025 or later version, which includes the Wan 2.2 nodes.
2. Download the three model files into ComfyUI's `models` folder (links are also in the [ComfyUI Wan 2.2 guide](https://docs.comfy.org/tutorials/video/wan/wan2_2)):

   | File | Folder | Size |
   |---|---|---|
   | [wan2.2_ti2v_5B_fp16.safetensors](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors) | `models/diffusion_models/` | 9.3 GB |
   | [umt5_xxl_fp8_e4m3fn_scaled.safetensors](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors) | `models/text_encoders/` | 6.3 GB |
   | [wan2.2_vae.safetensors](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors) | `models/vae/` | 1.3 GB |

3. Start ComfyUI (`python main.py`, or run the portable/desktop app) and leave it running.
4. Run `python -m studio.cli check`. ComfyUI and the three Wan files should show `OK`.
5. Produce the episode again: `python -m studio.cli produce episodes/ep001_alphabet_adventure.yaml`.
   Use `--no-motion` to skip moving shots, for example to test dialogue changes quickly.

**Your own clips:** made a clip some other way (in the ComfyUI app, or with a free online tool)? Add `clip: path/to/clip.mp4` under that scene's `motion:` block and it is used as-is.
**Writing motion prompts:** describe *movement only* (who moves, how), keep it to one action, and say "static camera".
The look comes from the picture. Prompts that describe new clothes or new characters cause drift.

## 9. Optional now, needed in later steps

```bash
# Ollama (script generation)  https://ollama.com
ollama pull qwen2.5:7b-instruct
python -m studio.cli generate --channel education --topic "numbers 1 to 5"

# ComfyUI (new scene illustrations) - needs an NVIDIA GPU with 8 GB+ VRAM
#   install ComfyUI + the "ComfyUI_IPAdapter_plus" custom nodes, put SDXL + IP-Adapter models in place
#   (file names in config/settings.yaml), then start it:  python main.py --listen
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `ffmpeg` not found | Install FFmpeg (section 2), then reopen the terminal |
| `Piper voice ... not found` | `python scripts/download_models.py` |
| `Real-ESRGAN unavailable` warning | Fine. Lanczos is used instead. For sharper output: `pip install torch spandrel` |
| Rendering is slow | Use `--preview`, or set `preset: veryfast` in `config/settings.yaml` |
| A moving shot looks wrong | Change its `prompt` or `seed` in the episode file, or remove its `motion:` block. The other shots stay cached |
| `ComfyUI workflow failed` | Run `python -m studio.cli check`: the Wan file names must match `config/settings.yaml` → `motion.models` |
| Voices sound wrong | Try other `speaker_id` values in `characters.yaml`, then delete `cache/voices/` |
