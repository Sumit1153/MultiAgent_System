# Research Desk: a multi-agent research assistant

Give it a topic and four cooperating roles, orchestrated with LangGraph, produce a cited report. It runs on a local
model through [Ollama](https://ollama.com), so no API keys are needed.

```mermaid
flowchart LR
    T[Topic] --> S[Search agent]
    S --> R[Reader agent]
    R --> W[Writer]
    W --> C[Critic]
    C -- score below 8 or unsupported claim --> W
    C -- pass or revision limit --> O[Cited report]
```

| Role | What it does |
|---|---|
| Search agent | Calls a web search tool (DuckDuckGo) and collects sources |
| Reader agent | Calls a scraping tool and takes notes on the top pages |
| Writer | Drafts a report that cites the numbered sources |
| Critic | Checks the draft against the sources and scores it out of 10 |

## Design decisions

- **LangGraph workflow.** Each step is a node, and the revise loop is a conditional edge. Pages are read in parallel.
- **Structured review.** The Critic returns a Pydantic object, including claims their source does not support.
- **Critic feedback loop.** A low score or an unsupported claim sends the draft back to the Writer. The highest scoring draft is kept.
- **Tool-call fallbacks.** Small models sometimes skip a tool call, so the pipeline then runs the tool itself.
- **Source checks.** The source list is built from search results, not by the model. Unknown citation numbers and links are flagged.
- **Safe scraping.** Local and private network addresses are refused, including through redirects.
- **One pipeline.** The web app and command line share the same code.

## Example

See [sample_report.md](sample_report.md) for an unedited report from a real run.

## Run it

Needs Python 3.10+ and Ollama.

```bash
ollama pull qwen2.5:3b
pip install -r requirements.txt
streamlit run app.py      # web app
python pipeline.py        # command line
```

If Ollama stops with a `CUDA error`, set `OLLAMA_NUM_GPU=0` (in PowerShell:
`$env:OLLAMA_NUM_GPU = "0"`) to run on the CPU. It is slower.

## Test

The tests use a fake model and fake web pages, so they need neither Ollama nor internet.

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Limitations

- Report quality depends on the local model; a 3B model can still misread a source.
- The Critic uses the same model as the Writer, so its score is not an independent measure.
- The claim support check is the model's own judgment and can miss errors.
- The private-address check does not defend against DNS rebinding.
