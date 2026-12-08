# KIDS AI ANIMATION STUDIO: Architecture and Analysis

This is the "first task" analysis: the recommended architecture, which tools are free, the hardware each one needs, how we keep Leo and Mia consistent, and how a full episode is made. Checked in December 2026.

---

## 1. Project analysis (short version)

| Goal | What it really needs | Hardest part |
|---|---|---|
| 4 videos a day (2 long + 2 Shorts) | A pipeline that runs unattended, with human approval at the end | Reliable rendering throughput |
| Leo and Mia must look identical everywhere | One locked character design, reused instead of re-invented each time | Image models drift; video models drift even more |
| Original stories, no repeats | An LLM plus a memory of everything already made | Keeping quality high at daily volume |
| Professional 2.5D look | Clean art, soft light, good camera work, good audio | Avoiding the "generic AI" look |
| Low cost, local tools | Open-source models that fit a consumer PC | Video generation is GPU-hungry |

**A key business risk.** YouTube's "inauthentic content" monetisation policy (updated July 2026) demonetises *mass-produced, repetitive* content that is "easy to make with AI… with little variation between videos". Daily volume is fine, but every episode must have a real story, a real lesson and visible variety. That is why the story memory, the human approval step and the strong recurring characters are central to this design, not optional extras.

---

## 2. Recommended architecture

```
                ┌──────────────────────── Streamlit dashboard (review, approve, status) ─────────────────────┐
                │                                                                                            │
 ┌──────────┐   │  ┌────────────┐   ┌────────────┐   ┌──────────────┐   ┌────────────┐   ┌───────────────┐   │
 │ Story    │──▶│  │ 1 Script   │──▶│ 2 Scene    │──▶│ 3 Voices     │──▶│ 4 Animate  │──▶│ 5 Assemble +  │   │
 │ memory   │◀──┼──│ (Ollama)   │   │ art        │   │ (Piper)      │   │ (2.5D cam, │   │ metadata +    │   │
 │ (SQLite) │   │  │ + repeat   │   │ (storyboard│   │ + subtitles  │   │ opt. Wan / │   │ thumbnail     │   │
 └──────────┘   │  │   check    │   │  /ComfyUI) │   │ + music/SFX  │   │ LTX shots) │   │ (FFmpeg)      │   │
                │  └────────────┘   └────────────┘   └──────────────┘   └────────────┘   └───────┬───────┘   │
                │                                                                                 ▼           │
                │                                                         output/<episode>/  → status: ready_for_review
                └────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Design principles**

1. **The episode YAML is the contract.** The LLM writes it, you can edit it by hand, and every later step reads it. One file holds the whole episode: scenes, dialogue, camera directions and sound effects.
2. **Character bible = single source of truth** (`assets/characters/characters.yaml`). Every prompt, voice and reference image comes from it.
3. **Every heavy step is a swappable backend.** Images can come from storyboard panels, ComfyUI on your PC, or ComfyUI on a rented GPU. The LLM can be Ollama or the offline template. The rest of the pipeline doesn't care which one is used.
4. **Animate like a TV studio, not like a text-to-video demo.** Real kids' shows reuse character rigs and backgrounds. We do the same: consistent stills and controlled camera motion first, then AI motion only for selected shots once you have the GPU for it. This is cheaper, faster and *far* more consistent.
5. **Nothing publishes automatically.** Episodes stop at `ready_for_review` until you approve them in the dashboard.

---

## 3. Tools: free or paid, and what hardware they need

| Job | Tool | Cost | Hardware | Status in this repo |
|---|---|---|---|---|
| Language | Python 3.10+ | Free | Any | ✅ |
| Story and script writing | **Ollama** + Qwen2.5-7B-Instruct (or Llama 3.1 8B, Gemma 2 9B) | Free | 8 GB VRAM *or* 16 GB RAM on CPU (slow but OK: ~1–3 min per script) | ✅ client built (`story_generator.py`), needs Ollama on your PC |
| Story memory | **SQLite** | Free | Any | ✅ working |
| Scene illustrations | **ComfyUI** + SDXL base (or a 2.5D/3D-cartoon SDXL fine-tune) | Free | NVIDIA 8 GB VRAM minimum, 12 GB comfortable. CPU-only is impractical (minutes per image) | ✅ API client + IP-Adapter workflow (`comfyui.py`), needs ComfyUI |
| Character consistency | **IP-Adapter Plus** (ComfyUI_IPAdapter_plus), later a **character LoRA** (kohya_ss / OneTrainer) | Free | LoRA training: 12 GB+ VRAM (~1 h per character), or rent a GPU for an hour | References are exported automatically; LoRA comes later |
| Upscaling | **Real-ESRGAN** anime 4x (via `spandrel` + PyTorch) | Free (BSD) | CPU OK (~20 s/panel on 4 cores), GPU much faster | ✅ working |
| Voices / narration | **Piper TTS** | Free (MIT), offline | Any CPU, real-time or faster | ✅ working. Kid voices made by pitch-shifting |
| Better voices (later) | Kokoro-82M, F5-TTS / XTTS-v2 voice cloning | Free models (check each licence for commercial use) | Kokoro: CPU OK. F5/XTTS: GPU recommended | Planned upgrade |
| Subtitles | Generated from the script with exact timings | Free | Any | ✅ `.srt` + burned-in captions |
| Music and SFX | Synthesised in NumPy (original, royalty-free) | Free | Any | ✅ working. Swap in your own tracks any time |
| AI character motion (moving shots) | **Wan 2.2 TI2V-5B** in ComfyUI | Free (Apache-2.0) | Fits **8 GB VRAM** with ComfyUI offloading; 720p clips take minutes each | ✅ built (`motion.py`): 5 shots in Episode 1, used automatically when ComfyUI runs |
| | Wan 2.2 14B I2V | Free | 16–24 GB VRAM (or quantised GGUF on 12–16 GB) | Best quality; rent a GPU if needed |
| | MiniMax H3 (open weights) | Free to download; licence excludes US/EU/UK/Korea and companies over US$20M revenue | Runs on an RTX 3060 with heavy offloading (slow) | Possible later alternative |
| | **LTX-2 / LTX-2.3** | Free (open weights; check the licence for revenue limits) | NVIDIA's guide: **16 GB VRAM min** (RTX 5070 Ti+), 64 GB RAM | Planned alternative |
| Video assembly | **FFmpeg** | Free | Any | ✅ working |
| MoviePy | MoviePy | Free | Any | Not used: piping frames straight into FFmpeg is faster and uses less memory |
| Dashboard | **Streamlit** | Free | Any | ✅ working |

**Things that cost money or need accounts (all optional):**
- **GPU rental** (RunPod, Vast.ai and similar) if your PC has no NVIDIA GPU or less than 8 GB VRAM. Typically well under US$1 per hour for a 24 GB card. You pay only while rendering.
- **YouTube Data API** (free, but needs a Google Cloud project and OAuth) for one-click upload *after* approval. Not built yet, by design.
- No paid AI APIs are used anywhere.

### Hardware tiers

| Your PC | What runs locally | Daily 4-video capacity |
|---|---|---|
| **No NVIDIA GPU, 16 GB RAM** | Everything in this demo (Piper, Real-ESRGAN on CPU, rendering, dashboard). Ollama on CPU works but is slow. | Yes for assembly. New illustrations need a rented GPU or a fixed library of scenes. |
| **NVIDIA 8 GB (RTX 3060 Ti / 4060)** | + SDXL with IP-Adapter in ComfyUI (~15–30 s per image), Ollama 7B on GPU, Wan 2.2 5B for short motion clips | Yes, with mostly 2.5D camera animation and a few AI-motion shots |
| **NVIDIA 12–16 GB (RTX 3060 12 GB / 4070 Ti / 5070 Ti)** | + LoRA training, LTX-2, more AI-motion shots | Comfortable |
| **NVIDIA 24 GB (RTX 3090 / 4090 / 5090)** | Everything incl. Wan 2.2 14B | Comfortable, mostly AI-animated |

> **To pick the final setup I need your PC specs:** GPU model and its VRAM, system RAM, and OS. On Windows: Task Manager → Performance → GPU. You can also run `python -m studio.cli check`.

---

## 4. How we keep Leo and Mia consistent

Consistency is built up in layers. Each layer catches what the one before it misses:

1. **Locked master design.** Your storyboard (`assets/reference/leo_mia_storyboard.png`) is the master reference. The character bible spells out every feature in fixed words (curly chestnut hair, yellow t-shirt, navy backpack, yellow bows, purple dungarees…) plus a colour palette. Prompts *never* describe the characters in new words.
2. **Reference crops.** The pipeline automatically crops 4 clean references per character (front, ¾, happy, sad) and builds a character sheet (`output/ep001/characters/`). These feed **IP-Adapter Plus** in ComfyUI, so every new scene is generated *looking at* the real Leo and Mia.
3. **Character LoRA (step 2 of development).** From the storyboard plus the best approved new images (~20–30 per character), train one small LoRA per child (trigger words `leo_kid`, `mia_kid`). That locks face shape, hair and outfit far more tightly than prompting alone. Training takes about an hour on a 12 GB GPU, or a rented GPU.
4. **Fixed style + seed + negative prompt.** The same style prompt, sampler and per-scene seed give stable lighting and rendering style across episodes.
5. **Reuse instead of regenerate.** Backgrounds (school, classroom, playground) are generated once and reused. Characters can be generated on plain backgrounds and composited in, the way real 2D studios work.
6. **Human gate.** The approval step in the dashboard rejects any off-model frame before it reaches YouTube. Approved frames grow the LoRA training set.
7. **Image-to-video only from approved stills.** When we add AI motion (Wan 2.2 / LTX), it always starts *from an approved on-model still*, never from text alone. Short clips (2–5 s) keep drift low.

---

## 5. How a complete animated episode gets made

| # | Step | Module | Episode 1 demo |
|---|---|---|---|
| 1 | Pick an unused topic, read past episodes from memory | `memory.py`, `story_generator.py` | Topic given in the brief |
| 2 | LLM writes the full episode YAML (scenes, dialogue, image prompts); repetition check; retry if too similar | `story_generator.py` | Hand-written script `episodes/ep001_alphabet_adventure.yaml` |
| 3 | Save to story memory | `memory.py` | ✅ |
| 4 | Export character references and character sheet | `storyboard.py` | ✅ 8 reference crops + sheet |
| 5 | Scene illustrations: storyboard panels, or ComfyUI + IP-Adapter for new episodes | `storyboard.py`, `comfyui.py` | ✅ storyboard panels cleaned and 4x AI-upscaled |
| 6 | Voices per character + narrator | `voices.py` | ✅ 48 lines (Piper) |
| 7 | Timeline from the real audio lengths | `voices.py` | ✅ |
| 8 | Subtitles (.srt + burned-in, colour-coded per speaker) | `subtitles.py` | ✅ |
| 9 | Music + SFX, music ducked under dialogue | `audio.py` | ✅ |
| 10 | Animation: camera follows the speaker, eased moves, push-ins, shake, sparkles, cross-fades. Action shots get real character motion from Wan 2.2 image-to-video, generated *from the approved scene picture* | `animate.py`, `motion.py` | ✅ 2.5D camera animation; moving shots run when ComfyUI is available |
| 11 | Assembly to H.264 MP4 1080p + vertical 9:16 Short | `animate.py` (FFmpeg) | ✅ |
| 12 | YouTube title, description with chapters, tags | `metadata.py` | ✅ |
| 13 | Thumbnail | `metadata.py` | ✅ |
| 14 | Save for review → approve/reject in the dashboard | `pipeline.py`, `dashboard/app.py` | ✅ |

### Planned development steps (one at a time, each working before the next)

1. **Episode 1 demo**: this pull request.
2. **ComfyUI on your PC**: generate new scenes for Episode 2 with IP-Adapter, then train the Leo and Mia LoRAs.
3. **Character motion**: ✅ Wan 2.2 moving shots are built. Next: test them on your GPU, tune the prompts, then add lip-sync for the talking shots.
4. **Ollama script generation** end to end, plus the Stories channel with its own character bibles.
5. **Better voices** (Kokoro / F5-TTS), real music library, intro and outro jingles.
6. **Batch scheduler** for 4 videos a day; optional YouTube upload *after* approval.

### Sources
- ComfyUI Wan 2.2 docs ("the 5B version should fit well on 8GB vram with ComfyUI native offloading"): https://docs.comfy.org/tutorials/video/wan/wan2_2
- NVIDIA LTX-2 quick-start guide (16 GB VRAM min, 64 GB RAM): https://www.nvidia.com/en-gb/geforce/news/rtx-ai-video-generation-guide
- YouTube inauthentic-content policy coverage (July 2026): https://techcrunch.com/2026/07/20/youtube-clarifies-policies-around-ai-slop-and-upsetting-videos/ and https://www.tubefilter.com/2026/07/13/youtube-inauthentic-content-monetization-policy-update/
