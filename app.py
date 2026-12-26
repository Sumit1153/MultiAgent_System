"""Research Desk: web front end. Run with: streamlit run app.py"""
import re

import requests
import streamlit as st

from agents import build_crew
from config import OLLAMA_BASE_URL, OLLAMA_MODEL
from pipeline import Result, run_research

st.set_page_config(page_title="Research Desk", page_icon="🔎", layout="wide")

EXAMPLES = [
    "How do multi-agent AI systems work?",
    "Recent progress in solid-state batteries",
    "How remote work changed city economies",
]


@st.cache_resource
def load_crew():
    return build_crew()


def ollama_status(model: str) -> str:
    """Return 'ready', 'missing' (model not pulled) or 'down' (Ollama not running)."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5)
        names = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception:
        return "down"
    wanted = model if ":" in model else f"{model}:latest"
    return "ready" if wanted in names else "missing"


def run(topic: str, pages: int, max_revisions: int) -> None:
    status, box = None, None

    def on_event(kind: str, text: str) -> None:
        nonlocal status, box
        if kind == "stage":
            if status:
                status.update(state="complete", expanded=False)
            status, box = st.status(text, expanded=True), None
        elif kind == "log":
            status.write(text)
        else:
            box = box or status.empty()
            box.markdown(text)

    try:
        st.session_state.result = run_research(
            topic, load_crew(), on_event, pages=pages, max_revisions=max_revisions
        )
        if status:
            status.update(state="complete", expanded=False)
    except Exception as e:
        if status:
            status.update(state="error")
        st.error(
            f"The run stopped: {e}\n\nCheck your internet connection, that Ollama is running "
            f"(`ollama serve`) and that the model is installed (`ollama pull {OLLAMA_MODEL}`)."
        )


def render(r: Result) -> None:
    score, first = r.draft.score, r.drafts[0].score
    m1, m2, m3, m4 = st.columns([1, 1, 1, 1.4])
    m1.metric(
        "Critic score",
        "Not parsed" if score is None else f"{score:g} / 10",
        f"{score - first:+g} after revision" if r.best and None not in (score, first) else None,
    )
    m2.metric("Sources", len(r.sources))
    m3.metric("Time taken", f"{r.seconds / 60:.1f} min")
    slug = re.sub(r"[^a-z0-9]+", "-", r.topic.lower()).strip("-")[:50] or "report"
    m4.download_button("Download report (.md)", r.to_markdown(), f"{slug}.md", "text/markdown")

    for warning in r.warnings:
        st.warning(warning)

    report, review, sources = st.tabs(["Report", "Critic review", "Sources"])
    with report:
        st.markdown(r.draft.report)
    with review:
        for i, d in enumerate(r.drafts):
            kept = " (kept)" if i == r.best else ""
            st.subheader(f"Draft {i + 1}{kept}")
            st.markdown(d.critique)
    with sources:
        for i, s in enumerate(r.sources, 1):
            st.markdown(f"**[{i}]** [{s['title'] or s['url']}]({s['url']})")
            st.caption(s["notes"] or s["snippet"])


with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Search agent** finds sources.\n"
        "2. **Reader agent** reads the pages.\n"
        "3. **Writer** drafts a cited report.\n"
        "4. **Critic** scores it and can send it back once."
    )
    pages = st.slider("Pages to read in full", 0, 3, 2, help="Fewer pages is faster.")
    max_revisions = st.slider("Maximum revisions", 0, 2, 1)
    st.divider()
    st.markdown(f"**Model:** `{OLLAMA_MODEL}`")
    status = ollama_status(OLLAMA_MODEL)
    if status == "ready":
        st.success("Ollama is running")
    elif status == "missing":
        st.warning(f"Model not installed: `ollama pull {OLLAMA_MODEL}`")
    else:
        st.error("Ollama is not reachable. Start it with `ollama serve`.")


def set_topic(t: str) -> None:
    st.session_state.topic_input = t


st.title("Research Desk")
st.write("Give the agents a topic. They search, read, write a report, and review it.")
c_input, c_go = st.columns([5, 1])
topic = c_input.text_input(
    "Research topic",
    key="topic_input",
    placeholder="What should the agents research?",
    label_visibility="collapsed",
)
go = c_go.button("Start research", type="primary")
for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    col.button(ex, on_click=set_topic, args=(ex,))
st.divider()

if go:
    if topic.strip():
        st.session_state.pop("result", None)
        run(topic.strip(), pages, max_revisions)
    else:
        st.warning("Enter a topic first.")

if "result" in st.session_state:
    render(st.session_state.result)
