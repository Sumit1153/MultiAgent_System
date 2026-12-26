"""Run without Ollama or internet: the model and the web are replaced by fakes."""
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import agents
import pipeline
import tools

PAGES = [{"title": f"Page {i}", "url": f"https://example.com/{i}", "snippet": "s"} for i in (1, 2)]


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, *args, **kwargs):
        return self


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "1"}])


@pytest.fixture(autouse=True)
def fake_web(monkeypatch):
    monkeypatch.setattr(tools, "search", lambda query: PAGES)
    monkeypatch.setattr(tools, "fetch_page_text", lambda url: f"text of {url}")


def crew_with(scores, reports=("first [1]", "second [2]"), responses=None):
    crew = agents.build_crew(FakeModel(responses=responses or [AIMessage(content="notes")]))
    scores = iter(scores)
    crew.writer = RunnableLambda(lambda _: reports[0])
    crew.reviser = RunnableLambda(lambda _: reports[1])
    crew.critic = RunnableLambda(lambda _: f"Score: {next(scores)}/10")
    return crew


def test_agents_call_their_tools():
    responses = [
        call("web_search", query="x"),
        AIMessage(content="found"),
        call("scrape_url", url=PAGES[0]["url"]),
        AIMessage(content="page one notes"),
    ]
    result = pipeline.run_research("x", crew_with([9], responses=responses), pages=1)
    assert [s["url"] for s in result.sources] == [p["url"] for p in PAGES]
    assert result.sources[0]["notes"] == "page one notes"


def test_falls_back_when_the_model_skips_the_tools():
    crew = crew_with([9])
    crew.summarizer = RunnableLambda(lambda inputs: inputs["page"])
    result = pipeline.run_research("x", crew, pages=1)
    assert result.sources[0]["notes"] == f"text of {PAGES[0]['url']}"


def test_low_score_triggers_revision():
    result = pipeline.run_research("x", crew_with([5, 8]), pages=0)
    assert [d.score for d in result.drafts] == [5, 8]
    assert result.draft.report == "second [2]"


def test_good_first_draft_is_not_revised():
    assert len(pipeline.run_research("x", crew_with([9]), pages=0).drafts) == 1


def test_worse_revision_is_discarded():
    result = pipeline.run_research("x", crew_with([6, 4]), pages=0)
    assert result.draft.report == "first [1]"


def test_no_sources_stops_the_run(monkeypatch):
    monkeypatch.setattr(tools, "search", lambda query: [])
    with pytest.raises(ValueError, match="No sources"):
        pipeline.run_research("x", crew_with([9]), pages=0)


def test_invented_citations_and_links_are_flagged():
    report, warnings = pipeline.clean_report(
        "Claim [7] https://made.up/page\n\n## Sources\n- https://other.example", PAGES
    )
    assert "Sources" not in report
    assert len(warnings) == 2


@pytest.mark.parametrize("text,score", [
    ("Score: 7/10", 7), ("**Score:** 8.5 / 10", 8.5), ("score - 6 out of 10", 6),
    ("Great report", None), ("Score: 85/10", None),
])
def test_parse_score(text, score):
    assert pipeline.parse_score(text) == score


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "http://localhost:11434", "http://127.0.0.1/",
    "http://192.168.1.1/", "http://169.254.169.254/",
])
def test_local_urls_are_refused(url):
    with pytest.raises(ValueError):
        tools.check_public_url(url)
