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
    crew.critic = RunnableLambda(lambda _: agents.Review(score=next(scores)))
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


def test_unsupported_claim_triggers_revision():
    crew = crew_with([9])
    reviews = iter([agents.Review(score=9, unsupported_claims=["made up"]), agents.Review(score=9)])
    crew.critic = RunnableLambda(lambda _: next(reviews))
    assert len(pipeline.run_research("x", crew, pages=0).drafts) == 2


def test_invalid_review_is_reported():
    def broken(_):
        raise ValueError("bad output")

    crew = crew_with([9])
    crew.critic = RunnableLambda(broken)
    result = pipeline.run_research("x", crew, pages=0)
    assert result.draft.score is None
    assert "This report was not reviewed." in result.warnings


def test_unreadable_page_moves_on_to_the_next(monkeypatch):
    def fetch(url):
        if url.endswith("/1"):
            raise ValueError("blocked")
        return "page two"

    monkeypatch.setattr(tools, "fetch_page_text", fetch)
    crew = crew_with([9])
    crew.summarizer = RunnableLambda(lambda inputs: inputs["page"])
    result = pipeline.run_research("x", crew, pages=1)
    assert [s["notes"] for s in result.sources] == ["", "page two"]


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "http://localhost:11434", "http://127.0.0.1/",
    "http://192.168.1.1/", "http://169.254.169.254/",
])
def test_local_urls_are_refused(url):
    with pytest.raises(ValueError):
        tools.check_public_url(url)


def test_long_titles_are_shortened():
    assert tools.shorten("Short") == "Short"
    assert len(tools.shorten("x" * 300)) == 103


def test_writer_prompts_ask_for_citations():
    for prompt in (agents.WRITER_PROMPT, agents.REVISION_PROMPT):
        values = {name: "x" for name in prompt.input_variables}
        assert agents.CITATION_RULE in prompt.format_messages(**values)[-1].content


def test_ads_are_not_sources():
    assert tools.is_ad("https://www.bing.com/aclick?ld=abc")
    assert not tools.is_ad("https://www.ibm.com/think/topics/multiagent-system")
