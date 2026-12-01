# Research Pilot

Research Pilot answers a research question with classified claims linked to excerpts from retrieved web pages. It uses LangGraph to coordinate extraction, critique, targeted re-search, revision, and human approval. The Streamlit interface shows the draft, evidence, and step-by-step run trace.

## Run locally

Use Python 3.11 or newer. In PowerShell, from the project directory, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GEMINI_API_KEY` and `TAVILY_API_KEY` in `.env`. `RESEARCH_PILOT_MODEL` defaults to `gemini-4-neon`. Gemini 4 Neon requires a paid-tier Gemini API project. If you already have a `.env` from the OpenAI setup, add `GEMINI_API_KEY` and change `RESEARCH_PILOT_MODEL` to `gemini-4-neon`. `RESEARCH_PILOT_DB` sets the SQLite checkpoint file.

The app uses low thinking for Gemini 4 Neon and counts both thinking and generated text against the call's output limit. Other Gemini models must support JSON Schema structured output. Existing OpenAI configurations still use `OPENAI_API_KEY` with their explicit OpenAI model ID.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

On macOS or Linux, use `.venv/bin/python` and copy `.env.example` with `cp`.

Try asking “What evidence links urban trees to lower summer surface temperatures?” Browse the claim cards and open the cited pages. Approve the draft to release its supported claims or reject it with an optional note. To reopen it after a restart, use the same SQLite file and open the run URL or enter the saved run ID in the sidebar.

## Workflow

1. **Retrieve.** Tavily searches for candidate URLs and extracts the pages' text. The workflow keeps up to eight pages and the first 2,000 characters of each retrieved page. Each page gets a stable source ID.
2. **Extract.** The extraction agent proposes up to six atomic claims and classifies each as empirical, definition, causal, forecast, or opinion. It cites exact excerpts using source IDs.
3. **Critique.** The critic evaluates each claim as supported, unsupported, or contradicted. Python also checks that the quoted text occurs in the referenced page, allowing whitespace differences, and resolves citation URLs from the saved sources.
4. **Revise.** The graph runs up to two targeted search queries per round, supplies new page text and the critic's findings to the revision agent, and checks the revised draft again. If the loop stops during a revision, the last fully reviewed draft remains available for approval.
5. **Review.** LangGraph interrupts after saving the supported draft to SQLite. An approval or rejection resumes the same run. A run with zero supported claims ends as incomplete. Only approved claims are released as published output.

The sidebar sets the revision cap, LLM token budget, and wall-clock budget for research work. The graph reserves a conservative allowance for prompt and schema input and caps the completion before dispatch. It charges the provider's reported usage when available and the reservation when usage is missing. The provider remains the authority for billing. The wall-clock budget bounds provider calls and excludes human review time. Cancellation stops the local wait, while a remote provider may still finish a submitted request.

The trace records search, page fetching, extraction, critique, revision, and review events, including outcomes, latency, token usage, budget charged, and iteration. SQLite stores the question, retrieved excerpts, and review decisions locally. The interface is intended for local, single-user use.

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Tests use mocked LLM and Tavily clients so they run without API keys or internet access. They cover the approval and rejection paths, checkpoint reopening, citation validation, targeted re-search, retrieval failures, and revision, token, and time limits.

## API references

- [Gemini 4 Neon](https://aistudio.google.com/docs/whats-new-gemini-4-neon)
- [Gemini GenerateContent API](https://aistudio.google.com/api-reference/generate-content)
- [LangGraph interrupts and resume](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)
- [Tavily Extract](https://docs.tavily.com/documentation/api-reference/endpoint/extract)
