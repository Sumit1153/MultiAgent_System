"""A LangGraph workflow: search -> read -> write -> critique, with a revise loop.

Used by both the command line (python pipeline.py) and the web app (app.py).
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import Crew, build_crew
from tools import scrape_url, web_search

PASS_SCORE = 8.0
# Keeps the sources, draft and review together inside the model's context window.
NOTES_BUDGET = 9000


@dataclass
class Draft:
    report: str
    critique: str
    score: float | None


@dataclass
class Result:
    topic: str
    sources: list[dict] = field(default_factory=list)  # title, url, snippet, notes
    drafts: list[Draft] = field(default_factory=list)
    best: int = 0
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def draft(self) -> Draft:
        return self.drafts[self.best]

    def to_markdown(self) -> str:
        sources = "\n".join(
            f"{i}. [{s['title'] or s['url']}]({s['url']})" for i, s in enumerate(self.sources, 1)
        )
        return (
            f"# {self.topic}\n\n{self.draft.report}\n\n## Sources\n\n{sources}\n\n"
            f"---\n\n## Critic review\n\n{self.draft.critique}\n"
        )


# on_event(kind, text): kind is "stage", "log" or "draft" (the text written so far).
OnEvent = Callable[[str, str], None]


def clean_report(report: str, sources: list[dict]) -> tuple[str, list[str]]:
    """Drop any model-written Sources section and flag citations or links we never retrieved."""
    report = re.split(r"(?im)^[#*\s-]*(?:sources|references)[*\s:]*$", report)[0].strip()
    warnings = []
    bad = sorted({int(n) for n in re.findall(r"\[(\d+)\]", report)} - set(range(1, len(sources) + 1)))
    if bad:
        warnings.append("Report cites source numbers that do not exist: " + ", ".join(map(str, bad)))
    known = {s["url"].rstrip("/") for s in sources}
    for url in dict.fromkeys(re.findall(r"https?://[^\s)\]>\"'<]+", report)):
        url = url.rstrip(".,;:")
        if url.rstrip("/") not in known:
            warnings.append(f"Report contains a link that was not retrieved: {url}")
    if not re.search(r"\[\d+\]", report):
        warnings.append("Report has no citations; check its claims against the sources.")
    return report, warnings


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b if isinstance(b, str) else b.get("text", "") for b in content)


def _run_agent(agent, prompt: str) -> list:
    return agent.invoke({"messages": [{"role": "user", "content": prompt}]})["messages"]


def _artifacts(messages: list, tool_name: str) -> list:
    return [m.artifact for m in messages if m.type == "tool" and m.name == tool_name and m.artifact]


def _search(crew: Crew, topic: str, on_event: OnEvent) -> list[dict]:
    messages = _run_agent(crew.search, f"Find reliable information about: {topic}")
    found = [r for batch in _artifacts(messages, "web_search") for r in batch]
    if not found:
        # Small local models sometimes answer without calling the tool.
        on_event("log", "The agent returned no search results, searching directly")
        call = {"name": "web_search", "args": {"query": topic}, "id": "direct", "type": "tool_call"}
        message = web_search.invoke(call)
        found = message.artifact or []
        if not found:
            raise ValueError(f"No sources found. {message.content}")
    unique = {r["url"]: r for r in found}
    return [{**r, "notes": ""} for r in unique.values()]


def _read(crew: Crew, topic: str, url: str) -> str:
    """Return notes on one page, or "" if it could not be read."""
    messages = _run_agent(crew.reader, f"Topic: {topic}\nRead and summarise this URL: {url}")
    pages = [p for p in _artifacts(messages, "scrape_url") if p["url"] == url]
    if pages:
        return _text(messages[-1].content).strip() if pages[-1]["text"] else ""
    # The agent skipped the tool or read a different URL: do not trust its summary.
    call = {"name": "scrape_url", "args": {"url": url}, "id": "direct", "type": "tool_call"}
    page = scrape_url.invoke(call).artifact["text"]
    return crew.summarizer.invoke({"topic": topic, "page": page}).strip() if page else ""


def _format_sources(sources: list[dict]) -> str:
    per_source = NOTES_BUDGET // len(sources)
    return "\n\n".join(
        f"[{i}] {s['title']}\n{s['url']}\n{(s['notes'] or s['snippet'])[:per_source]}"
        for i, s in enumerate(sources, 1)
    )


def _write(chain, inputs: dict, on_event: OnEvent) -> str:
    out = ""
    for piece in chain.stream(inputs):
        out += piece
        on_event("draft", out)
    return out.strip()


class State(TypedDict, total=False):
    report: str
    critique: str
    score: float | None
    unsupported: list[str]
    revisions: int


def build_graph(
    crew: Crew, result: Result, on_event: OnEvent = lambda kind, text: None,
    pages: int = 2, max_revisions: int = 1,
):
    """Build the workflow. Sources and drafts are collected in result."""
    warnings_per_draft: list[list[str]] = []

    def inputs() -> dict:
        return {"topic": result.topic, "research": _format_sources(result.sources)}

    def search_node(state: State):
        on_event("stage", "Search agent is looking for sources")
        result.sources = _search(crew, result.topic, on_event)
        on_event("log", f"Found {len(result.sources)} sources")
        return {"revisions": 0}

    def read_node(state: State):
        on_event("stage", "Reader agent is reading the sources")
        waiting, read = list(result.sources), 0
        with ThreadPoolExecutor(max_workers=max(pages, 1)) as pool:
            while waiting and read < pages:
                batch, waiting = waiting[: pages - read], waiting[pages - read:]
                for source in batch:
                    on_event("log", f"Reading {source['url']}")
                notes = pool.map(lambda s: _read(crew, result.topic, s["url"]), batch)
                for source, text in zip(batch, notes):
                    source["notes"] = text
                    if text:
                        read += 1
                    else:
                        on_event("log", f"Could not read {source['url']}")
        return {}

    def write_node(state: State):
        on_event("stage", "Writer is drafting the report")
        return {"report": _write(crew.writer, inputs(), on_event)}

    def critique_node(state: State):
        report, warnings = clean_report(state["report"], result.sources)
        on_event("stage", "Critic is reviewing the report")
        try:
            review = crew.critic.invoke({**inputs(), "report": report})
        except ValueError:  # the model's reply did not match the schema
            review = None
        if review is None:
            score, unsupported, critique = None, [], "The critic did not return a valid review."
            warnings = warnings + ["This report was not reviewed."]
        else:
            score, unsupported, critique = review.score, review.unsupported_claims, review.to_markdown()
            warnings = warnings + [f"Possibly unsupported: {claim}" for claim in unsupported]
        result.drafts.append(Draft(report, critique, score))
        warnings_per_draft.append(warnings)
        # A revision can make things worse, so keep the highest scoring draft.
        result.best = max(
            range(len(result.drafts)),
            key=lambda i: -1 if result.drafts[i].score is None else result.drafts[i].score,
        )
        result.warnings = warnings_per_draft[result.best]
        on_event("log", f"Critic score: {score if score is not None else 'not available'}")
        return {"report": report, "critique": critique, "score": score, "unsupported": unsupported}

    def revise_node(state: State):
        on_event("stage", "Writer is revising the report")
        values = {**inputs(), "report": state["report"], "critique": state["critique"]}
        return {"report": _write(crew.reviser, values, on_event), "revisions": state["revisions"] + 1}

    def after_critique(state: State) -> str:
        passed = state["score"] is None or (state["score"] >= PASS_SCORE and not state["unsupported"])
        return END if passed or state["revisions"] >= max_revisions else "revise"

    g = StateGraph(State)
    g.add_node("search", search_node)
    g.add_node("read", read_node)
    g.add_node("write", write_node)
    g.add_node("critique", critique_node)
    g.add_node("revise", revise_node)
    g.add_edge(START, "search")
    g.add_edge("search", "read")
    g.add_edge("read", "write")
    g.add_edge("write", "critique")
    g.add_conditional_edges("critique", after_critique, ["revise", END])
    g.add_edge("revise", "critique")
    return g.compile()


def run_research(
    topic: str,
    crew: Crew | None = None,
    on_event: OnEvent = lambda kind, text: None,
    pages: int = 2,
    max_revisions: int = 1,
) -> Result:
    crew = crew or build_crew()
    started = time.time()
    result = Result(topic=topic)
    graph = build_graph(crew, result, on_event, pages, max_revisions)
    graph.invoke({}, config={"recursion_limit": 10 + 2 * max_revisions})
    result.seconds = time.time() - started
    return result


def main() -> None:
    topic = input("Enter your research topic: ").strip()
    if not topic:
        raise SystemExit("Enter a topic.")

    def show(kind: str, text: str) -> None:
        if kind != "draft":
            print(f"\n== {text}" if kind == "stage" else f"   {text}")

    result = run_research(topic, on_event=show)
    print("\n" + result.to_markdown())
    for warning in result.warnings:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
