"""Research Desk: Streamlit front end for the multi-agent pipeline in Agents.py.

Run from the MultiAgent_System folder:
    streamlit run app.py
"""
import re
import time

import requests
import streamlit as st
st.set_page_config(page_title="Research Desk", page_icon="🔎", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'Newsreader', Georgia, serif; font-weight: 600; letter-spacing: -0.01em; }
h1 { font-size: 2.6rem !important; }
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] p,
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] li {
    font-family: 'Newsreader', Georgia, serif; font-size: 1.1rem; line-height: 1.7;
}
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] { max-width: 78ch; }
[data-testid="stBaseButton-primary"], button[kind="primary"] {
    background-color: #0F6E7A; border-color: #0F6E7A; color: #fff;
}
[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover {
    background-color: #0B5560; border-color: #0B5560; color: #fff;
}
</style>
""",
    unsafe_allow_html=True,
)

OLLAMA_URL = "http://localhost:11434"
URL_RE = re.compile(r"https?://[^\s)\]>\"'<]+")
EXAMPLES = [
    "How do multi-agent AI systems work?",
    "Recent progress in solid-state batteries",
    "How remote work changed city economies",
]


# ------------------------------------------------------------------
# Loading and helpers
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading agents...")
def load_pipeline():
    import Agents  # builds the Ollama model; connects only when invoked

    return {
        "search": Agents.build_search_agent(),
        "reader": Agents.build_reader_agent(),
        "writer": Agents.writer_chain,
        "critic": Agents.critic_chain,
        "model": Agents.llm.model,
    }


def ollama_status(model: str) -> str:
    """Return 'ready', 'missing' (model not pulled) or 'down' (Ollama not running)."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.5)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return "ready" if any(n == model or n.startswith(model) for n in names) else "missing"
    except Exception:
        return "down"


def as_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
    return str(content)


def run_agent(agent, prompt: str, step) -> tuple[str, list[str]]:
    """Stream an agent, log its tool calls into `step`, return (final text, raw tool outputs)."""
    seen, last, raw = 0, None, []
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": prompt}]}, stream_mode="values"
    ):
        msgs = chunk["messages"]
        for m in msgs[seen:]:
            if m.type == "ai" and getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    args = ", ".join(f"{k}={v}" for k, v in tc["args"].items())
                    step.write(f"Calling `{tc['name']}` with {args}")
            elif m.type == "tool":
                body = as_text(m.content)
                raw.append(body)
                step.write(f"`{m.name}` returned {len(body):,} characters")
        seen, last = len(msgs), msgs[-1]
    text = as_text(last.content).strip() if last is not None else ""
    return (text or "\n\n".join(raw)), raw


def stream_chain(chain, inputs: dict, step) -> str:
    """Stream a prompt|llm|parser chain into a live text box inside `step`."""
    box, out = step.empty(), ""
    for piece in chain.stream(inputs):
        out += piece
        box.markdown(out + " ▌")
    box.markdown(out)
    return out.strip()


def parse_score(critique: str):
    m = re.search(r"Score:\s*(\d+(?:\.\d+)?)\s*/\s*10", critique)
    return m.group(1) if m else None


# ------------------------------------------------------------------
# The pipeline run
# ------------------------------------------------------------------
def run_pipeline(topic: str, use_reader: bool) -> None:
    pipe = load_pipeline()
    started, step = time.time(), None
    bar = st.progress(0.0, text="Starting")
    res = {"topic": topic, "search_notes": "", "reader_notes": ""}
    raw_all: list[str] = []

    try:
        # 1. Search agent
        step, t = st.status("Search agent is looking for sources", expanded=True), time.time()
        search_text, raw = run_agent(
            pipe["search"], f"Research this topic and list the best sources with URLs: {topic}", step
        )
        raw_all += raw
        res["search_notes"] = search_text
        step.update(label=f"Search agent finished in {time.time() - t:.0f} s", state="complete", expanded=False)
        bar.progress(0.25, text="Sources found")

        # 2. Reader agent (optional, it is the slowest step)
        if use_reader:
            step, t = st.status("Reader agent is opening the best page", expanded=True), time.time()
            context = search_text if URL_RE.search(search_text) else "\n\n".join(raw)
            reader_text, raw = run_agent(
                pipe["reader"],
                f"Topic: {topic}\n\nSearch results:\n{context}\n\n"
                "Pick the single most relevant URL, scrape it, and summarise what it says "
                "about the topic. Keep the source URL.",
                step,
            )
            raw_all += raw
            res["reader_notes"] = reader_text
            step.update(label=f"Reader agent finished in {time.time() - t:.0f} s", state="complete", expanded=False)
        bar.progress(0.5, text="Research gathered")

        research = f"{res['search_notes']}\n\n{res['reader_notes']}".strip()
        if not research:
            raise ValueError("The agents returned no research to write from.")

        # 3. Writer
        step, t = st.status("Writer is drafting the report", expanded=True), time.time()
        res["report"] = stream_chain(pipe["writer"], {"topic": topic, "research": research}, step)
        step.update(label=f"Report drafted in {time.time() - t:.0f} s", state="complete", expanded=False)
        bar.progress(0.75, text="Report drafted")

        # 4. Critic
        step, t = st.status("Critic is reviewing the report", expanded=True), time.time()
        res["critique"] = stream_chain(pipe["critic"], {"report": res["report"]}, step)
        step.update(label=f"Review finished in {time.time() - t:.0f} s", state="complete", expanded=False)
        bar.progress(1.0, text="Done")

    except Exception as e:
        if step is not None:
            step.update(state="error")
        bar.empty()
        st.error(
            f"The run stopped: {e}\n\n"
            f"Check that Ollama is running (`ollama serve`) and the model is installed "
            f"(`ollama pull {pipe['model']}`)."
        )
        return

    haystack = "\n".join([research, res["report"]] + raw_all)
    res["sources"] = list(dict.fromkeys(u.rstrip(".,;:") for u in URL_RE.findall(haystack)))
    res["seconds"] = time.time() - started
    st.session_state.result = res


# ------------------------------------------------------------------
# Results
# ------------------------------------------------------------------
def render_results(r: dict) -> None:
    score = parse_score(r["critique"])
    m1, m2, m3, m4 = st.columns([1, 1, 1, 1.4])
    m1.metric("Critic score", f"{score} / 10" if score else "Not parsed")
    m2.metric("Sources found", len(r["sources"]))
    m3.metric("Time taken", f"{r['seconds'] / 60:.1f} min")

    slug = re.sub(r"[^a-z0-9]+", "-", r["topic"].lower()).strip("-")[:50] or "report"
    markdown = f"# {r['topic']}\n\n{r['report']}\n\n---\n\n## Critic review\n\n{r['critique']}\n"
    m4.download_button("Download report (.md)", markdown, f"{slug}.md", "text/markdown", use_container_width=True)

    tab_report, tab_critic, tab_notes, tab_sources = st.tabs(
        ["Report", "Critic review", "Research notes", "Sources"]
    )
    with tab_report:
        st.markdown(r["report"])
    with tab_critic:
        st.markdown(r["critique"])
    with tab_notes:
        st.subheader("Search agent")
        st.markdown(r["search_notes"] or "No notes.")
        st.subheader("Reader agent")
        st.markdown(r["reader_notes"] or "The reader step was skipped or returned nothing.")
    with tab_sources:
        if r["sources"]:
            st.markdown("\n".join(f"- [{u}]({u})" for u in r["sources"]))
        else:
            st.write("No URLs were found in the research.")


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
try:
    pipe = load_pipeline()
except Exception as e:
    st.error(
        f"Could not load Agents.py: {e}\n\n"
        "Run this app from the MultiAgent_System folder and install the dependencies:\n\n"
        "`pip install streamlit langchain langchain-ollama langchain-community ddgs requests beautifulsoup4`"
    )
    st.stop()

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Search agent** finds sources on the web.\n"
        "2. **Reader agent** opens the best page and summarises it.\n"
        "3. **Writer** turns the notes into a structured report.\n"
        "4. **Critic** scores the report and lists improvements."
    )
    use_reader = st.toggle("Read the top page in full", value=True, help="Turn off for a faster run.")

    status = ollama_status(pipe["model"])
    st.divider()
    st.markdown(f"**Model:** `{pipe['model']}`")
    if status == "ready":
        st.success("Ollama is running")
    elif status == "missing":
        st.warning(f"Ollama is running but `{pipe['model']}` is not installed.\n\n`ollama pull {pipe['model']}`")
    else:
        st.error("Ollama is not reachable. Start it with `ollama serve`.")

    if st.button("Clear results", use_container_width=True):
        st.session_state.pop("result", None)
        st.rerun()

st.title("Research Desk")
st.write("Give the agents a topic. They search, read, write a report, and review it.")


def set_topic(t: str) -> None:
    st.session_state.topic_input = t


c_input, c_go = st.columns([5, 1])
topic = c_input.text_input(
    "Research topic",
    key="topic_input",
    placeholder="What should the agents research?",
    label_visibility="collapsed",
)
go = c_go.button("Start research", type="primary", use_container_width=True)

ex_cols = st.columns(len(EXAMPLES))
for col, ex in zip(ex_cols, EXAMPLES):
    col.button(ex, key=f"ex_{ex}", on_click=set_topic, args=(ex,), use_container_width=True)

st.divider()

if go:
    if topic.strip():
        st.session_state.pop("result", None)
        run_pipeline(topic.strip(), use_reader)
    else:
        st.warning("Enter a topic first.")

if "result" in st.session_state:
    render_results(st.session_state.result)
elif not go:
    st.info("Enter a topic and press Start research. A full run on a local model can take a few minutes.")
