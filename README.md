# Talent Market Scout

A human-in-the-loop agent built with LangGraph and LangChain. It takes a hiring request (role, location, optional details), asks the user to clarify if needed, fetches real job postings from the Adzuna API, and writes a market brief: demand, pay, skills, recommendations and a hiring outlook. Every number in the brief is computed in code from the postings it fetched.

## How it works

```mermaid
flowchart TD
    A[intake] --> B[clarify_check]
    B -- unclear --> C[ask_user<br/>interrupt]
    C --> B
    B -- clear --> D[plan_search]
    D -. optional .-> E[approve_plan<br/>interrupt]
    D --> F[fetch_postings<br/>model calls search_jobs tool]
    E --> F
    F -- too few, under 2 retries --> G[broaden_search]
    G --> F
    F -- enough, or retries used --> H[plan_batches]
    H -- Send per batch --> I[analyse_batch]
    I --> J[aggregate<br/>pure code]
    J --> K[write_brief]
```

Two routing decisions live in the graph as conditional edges:

- `route_clarify`: pause and ask, or skip to planning.
- `route_enough`: enough title-matching postings (default 25), or broaden and fetch again. Maximum 2 broadening rounds, then it continues and says so in the brief.

Division of work:

| Done by the LLM | Done by code |
|---|---|
| Decide if the request is ambiguous and write 1 to 3 questions | Salary normalisation, median and quartiles |
| Plan the search and widen it when results are thin | Skill counting (once per posting) and spelling merge |
| Choose tool calls to the jobs API | Employer ranking, recency, de-duplication |
| Mark each posting relevant or not and list its skills | Confidence tags and posting counts |
| Write the wording of the brief and pick the outlook | Number check: invented numbers are replaced by the computed sentence |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in the keys
```

Keys needed:

- An LLM key for one provider (`LLM_PROVIDER` = anthropic, openai or google). Model names default to sensible values; set `LLM_MODEL` and `LLM_FALLBACK_MODEL` if yours differ.
- A free Adzuna key: register at https://developer.adzuna.com and put the app id and key in `.env`.

## Run

Command line:

```bash
python -m scout --role "Data Analyst" --location "Bangalore"
python -m scout --role "Engineer" --location "Texas"
python -m scout --role "Data Analyst" --location "Pune" --approve-plan
```

Output goes to `samples/<role>-<location>/` as `brief.json`, `brief.md` and `questions.json`. Use `--out` to change the folder and `--answer` (repeatable) to give scripted answers.

Web UI (handles both pauses):

```bash
streamlit run app.py
```

Tests (no API keys needed, they use fake LLM and jobs data):

```bash
python -m pytest -q
```

## The pauses

- Clarify pause: `interrupt()` inside `ask_user` returns `{"type": "clarify", "questions": [...]}`. Resume with `Command(resume=answers)` on the same `thread_id`. The graph goes back to `clarify_check`, which re-reads the answers. Vague answers do not loop forever: after 2 rounds the agent picks the most common reading and records an assumption.
- Plan approval pause (optional, `--approve-plan` or the sidebar toggle): shows the search plan, accepts edits to titles, location and date range.
- State survives the pause through `MemorySaver`. It lives in memory, so a restart loses paused runs.

## Confidence tags

| Tag | Rule |
|---|---|
| High | 30 or more postings behind the finding |
| Medium | 10 to 29 postings |
| Low | fewer than 10 |
| Pay findings | capped at Medium when under 30% of postings disclose pay, because disclosing employers are a biased sample |

## Known limitations

- Adzuna returns short description snippets, so skills are read from a few hundred characters, not the full job text. Skill counts are lower than reality.
- Adzuna has no remote or on-site filter. `work_mode` is passed to the model as context only.
- The hiring outlook uses demand-side data only. Postings cannot show how many candidates exist.
- Pay is annual, in the local currency of the country searched. No currency conversion is done; a requested currency that differs is noted in the brief.
- Relevance is a two-step filter: a title match in code, then the model's relevance flag. A new job title with no words in common with the plan is missed.
- Paused runs live in memory only.
- Written for Adzuna's documented countries; check `SUPPORTED_COUNTRIES` in `scout/config.py` against your account.
- Tested with fake data only in development. Run the two sample runs against the live APIs before submitting.

## Project layout

```
scout/
  models.py    Pydantic schemas (request, plan, analysis, brief)
  state.py     typed graph state and reducers
  nodes.py     one method per graph node, plus routing functions
  graph.py     StateGraph wiring
  jobs.py      Adzuna client with retries and the search_jobs @tool
  analysis.py  salary, skills, employers, recency, confidence, number check
  llm.py       provider setup, structured output with retry and fallback
  prompts.py   all prompts
  render.py    brief to Markdown
  runner.py    start and resume helper used by the CLI and the UI
  cli.py       command line
app.py         Streamlit UI
tests/         47 offline tests
```
