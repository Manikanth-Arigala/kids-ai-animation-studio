"""KIDS AI ANIMATION STUDIO - Streamlit dashboard.

Run from the project root:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.config import load_characters, load_settings  # noqa: E402
from studio.memory import PIPELINE_STEPS, StoryMemory  # noqa: E402
from studio.models import load_episode  # noqa: E402

st.set_page_config(page_title="KIDS AI ANIMATION STUDIO", page_icon="🎬", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.studio-title {font-size: 2.1rem; font-weight: 800; letter-spacing: .04em;
  background: linear-gradient(90deg,#2166cc,#7e57c2,#e91e63); -webkit-background-clip: text; color: transparent;}
.pill {display:inline-block;padding:2px 10px;border-radius:12px;font-size:.8rem;font-weight:700;color:#fff;}
</style>""", unsafe_allow_html=True)

settings = load_settings()
memory = StoryMemory(settings.database)
STATUS_COLOURS = {"draft": "#9e9e9e", "in_production": "#ff9800", "ready_for_review": "#2196f3",
                  "approved": "#4caf50", "rejected": "#f44336", "failed": "#b71c1c"}
STEP_ICONS = {"done": "✅", "running": "⏳", "failed": "❌", "pending": "⬜", "skipped": "➖"}


def pill(status: str) -> str:
    return f"<span class='pill' style='background:{STATUS_COLOURS.get(status, '#777')}'>{status.replace('_', ' ')}</span>"


def episode_files() -> list[Path]:
    return sorted((ROOT / "episodes").glob("*.yaml"))


def episode_card(e: dict) -> None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        c1.markdown(f"**{e['title']}**  \n`{e['id']}` · {e['kind']} · {pill(e['status'])}", unsafe_allow_html=True)
        c1.caption(e["plot"][:220])
        steps = memory.steps(e["id"])
        done = sum(1 for s in PIPELINE_STEPS if steps.get(s, {}).get("status") == "done")
        c2.progress(done / len(PIPELINE_STEPS), text=f"Production {done}/{len(PIPELINE_STEPS)} steps")
        c2.write(" ".join(f"{STEP_ICONS.get(steps.get(s, {}).get('status', 'pending'))} {s}" for s in PIPELINE_STEPS))


def channel_page(channel: str, label: str) -> None:
    st.subheader(label)
    eps = memory.episodes(channel)
    target = 2  # one long video + one Short per day
    c = st.columns(4)
    c[0].metric("Episodes", len(eps))
    c[1].metric("Ready for review", sum(e["status"] == "ready_for_review" for e in eps))
    c[2].metric("Approved", sum(e["status"] == "approved" for e in eps))
    c[3].metric("Daily target", f"{target} videos")
    if not eps:
        st.info("No episodes yet. Use the Script Generator, or produce Episode 1 from Video Production.")
    for e in eps:
        episode_card(e)


def page_script_generator() -> None:
    st.subheader("Script Generator")
    st.caption("Writes a new episode with the local Ollama LLM, checking Story History first to avoid repeats.")
    c1, c2, c3 = st.columns(3)
    channel = c1.selectbox("Channel", ["education", "stories"])
    topic = c2.text_input("Topic (blank = next unused topic)")
    minutes = c3.slider("Length (minutes)", 1.0, 6.0, 3.0, 0.5)
    if st.button("✍️ Generate script", type="primary"):
        from studio.story_generator import StoryGenerator
        with st.spinner(f"Asking {settings.section('llm')['model']} ..."):
            try:
                path = StoryGenerator(memory).generate(channel, topic or None, minutes=minutes)
                st.success(f"Saved {path.name}")
                st.code(path.read_text(encoding="utf-8"), language="yaml")
            except Exception as exc:
                st.error(f"Generation failed: {exc}. Is Ollama running? (ollama serve, ollama pull "
                         f"{settings.section('llm')['model']})")
    st.divider()
    st.markdown("**Check an idea for repetition**")
    t = st.text_input("Idea title", "Leo learns the alphabet")
    p = st.text_area("Idea plot", "Mia teaches Leo the letters A, B and C at school.")
    if st.button("Check against Story History"):
        hits = memory.check_repetition(t, p)
        st.write(hits or "✅ Fresh idea - nothing similar found.")


def page_characters() -> None:
    st.subheader("Character Library")
    bible = load_characters()
    st.caption(bible["style"]["prompt"])
    for key, c in bible["characters"].items():
        with st.container(border=True):
            st.markdown(f"### {c['name']}" + (f" · age {c['age']}" if c.get("age") else ""))
            st.write(c.get("role", ""), "—", c.get("personality", ""))
            if c.get("appearance"):
                st.caption(c["appearance"])
            refs = []
            for ep_dir in sorted(settings.output_dir.glob("*/characters")):
                refs += [ep_dir / f"{r['name']}.png" for r in c.get("reference_images", [])]
            refs = [r for r in refs if r.exists()][:4]
            if refs:
                st.image([str(r) for r in refs], width=180)
            v = c["voice"]
            st.write(f"🎙️ Voice: `{v['model']}` speaker {v.get('speaker_id', 0)}, pitch +{v.get('pitch_semitones', 0)} st")
    sheets = sorted(settings.output_dir.glob("*/characters/character_sheet.png"))
    if sheets:
        st.image(str(sheets[0]), caption="Character sheet", use_container_width=True)


def page_scenes() -> None:
    st.subheader("Scene Generator")
    files = episode_files()
    if not files:
        return
    f = st.selectbox("Episode", files, format_func=lambda p: p.stem)
    ep = load_episode(f)
    scene_dir = settings.output_dir / ep.id / "scenes"
    for s in ep.scenes:
        with st.container(border=True):
            c1, c2 = st.columns([2, 3])
            img = scene_dir / f"scene_{s.id:02d}.jpg"
            if img.exists():
                c1.image(str(img))
            else:
                c1.info("Not generated yet")
            c2.markdown(f"**Scene {s.id}: {s.name}**")
            for ln in s.lines:
                c2.write(f"**{ln.speaker.title()}:** {ln.text}")


def page_voices() -> None:
    st.subheader("Voice Generator")
    bible = load_characters()["characters"]
    speaker = st.selectbox("Character", list(bible))
    text = st.text_input("Line", "Hello! Let's learn the alphabet together!")
    if st.button("🎙️ Generate voice"):
        from studio.voices import generate_line
        try:
            st.audio(str(generate_line(text, speaker, settings.cache_dir / "voices")))
        except Exception as exc:
            st.error(str(exc))
    st.divider()
    for vdir in sorted(settings.output_dir.glob("*/voices")):
        with st.expander(f"Voice clips · {vdir.parent.name}"):
            for w in sorted(vdir.glob("*.wav"))[:60]:
                st.caption(w.stem)
                st.audio(str(w))


def page_production() -> None:
    st.subheader("Video Production")
    files = episode_files()
    f = st.selectbox("Episode script", files, format_func=lambda p: p.stem)
    c1, c2 = st.columns(2)
    preview = c1.checkbox("Fast preview (960x540, 12 fps)", value=True)
    seconds = c2.number_input("Only first N seconds (0 = all)", 0, 900, 0)
    if st.button("🎬 Produce video", type="primary"):
        cmd = [sys.executable, "-m", "studio.cli", "produce", str(f)] + (["--preview"] if preview else []) \
              + (["--seconds", str(seconds)] if seconds else [])
        log = st.empty()
        lines: list[str] = []
        with st.spinner("Producing ... this can take several minutes"):
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:  # type: ignore[union-attr]
                lines.append(line.rstrip())
                log.code("\n".join(lines[-18:]))
            proc.wait()
        st.success("Done - see Video Preview") if proc.returncode == 0 else st.error("Production failed (see log)")


def page_history() -> None:
    st.subheader("Story History")
    eps = memory.episodes()
    if not eps:
        st.info("Story memory is empty.")
        return
    st.dataframe([{k: (", ".join(v) if isinstance(v, list) else v) for k, v in e.items()
                   if k in ("id", "channel", "title", "topics", "locations", "lesson", "status", "created_at")}
                  for e in eps], use_container_width=True)
    pick = st.selectbox("Read script", [e["id"] for e in eps])
    for d in memory.dialogue(pick):
        st.write(f"`S{d['scene_no']}` **{d['speaker'].title()}:** {d['text']}")


def page_preview() -> None:
    st.subheader("Video Preview")
    for e in memory.episodes():
        out = settings.output_dir / e["id"]
        if not (out / "episode.mp4").exists():
            continue
        st.markdown(f"### {e['title']}  {pill(e['status'])}", unsafe_allow_html=True)
        c1, c2 = st.columns([3, 1])
        c1.video(str(out / "episode.mp4"))
        if (out / "short.mp4").exists():
            c2.video(str(out / "short.mp4"))
            c2.caption("YouTube Short (9:16)")


def page_export() -> None:
    st.subheader("Export and Approval")
    st.caption("Nothing is published automatically. Approve or reject each finished video here.")
    for e in memory.episodes():
        out = settings.output_dir / e["id"]
        with st.container(border=True):
            st.markdown(f"**{e['title']}** `{e['id']}` {pill(e['status'])}", unsafe_allow_html=True)
            c1, c2 = st.columns([1, 2])
            if (out / "thumbnail.jpg").exists():
                c1.image(str(out / "thumbnail.jpg"))
            if (out / "youtube.json").exists():
                meta = json.loads((out / "youtube.json").read_text(encoding="utf-8"))
                c2.text_input("Title", meta["title"], key=f"t{e['id']}")
                c2.text_area("Description", meta["description"], height=180, key=f"d{e['id']}")
                c2.caption("Tags: " + ", ".join(meta["tags"]))
            notes = st.text_input("Review notes", e.get("review_notes") or "", key=f"n{e['id']}")
            b1, b2, b3 = st.columns(3)
            if b1.button("✅ Approve", key=f"a{e['id']}"):
                memory.set_status(e["id"], "approved", notes)
                st.rerun()
            if b2.button("❌ Reject", key=f"r{e['id']}"):
                memory.set_status(e["id"], "rejected", notes)
                st.rerun()
            if (out / "episode.mp4").exists():
                b3.download_button("⬇️ Download MP4", (out / "episode.mp4").read_bytes(),
                                   file_name=f"{e['id']}.mp4", key=f"dl{e['id']}")


PAGES = {
    "🎓 Education Channel": lambda: channel_page("education", "Education Channel · Leo & Mia"),
    "📚 Stories Channel": lambda: channel_page("stories", "Stories Channel"),
    "✍️ Script Generator": page_script_generator,
    "🧒 Character Library": page_characters,
    "🖼️ Scene Generator": page_scenes,
    "🎙️ Voice Generator": page_voices,
    "🎬 Video Production": page_production,
    "🗂️ Story History": page_history,
    "▶️ Video Preview": page_preview,
    "✅ Export and Approval": page_export,
}

st.sidebar.markdown("<div class='studio-title'>KIDS AI<br>ANIMATION STUDIO</div>", unsafe_allow_html=True)
choice = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
st.sidebar.divider()
all_eps = memory.episodes()
st.sidebar.caption(f"{len(all_eps)} episodes in memory · "
                   f"{sum(e['status'] == 'ready_for_review' for e in all_eps)} waiting for review")
PAGES[choice]()
