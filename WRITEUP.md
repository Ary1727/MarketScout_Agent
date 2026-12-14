# Talent Market Scout: write-up

## Architecture

One LangGraph `StateGraph` with a typed state (`ScoutState`). Nodes: intake, clarify_check, ask_user, plan_search, (approve_plan), fetch_postings, broaden_search, plan_batches, analyse_batch (run in parallel with `Send`), aggregate, write_brief.

State fields: `request` (parsed hiring request), `qa` (questions and answers, append-only), `plan` (search plan), `postings` (dict keyed by a hash of title, company and location, so duplicates merge by themselves), `search_rounds`, `batch_results` (append-only, filled by the parallel batches), `metrics` (all numbers), `brief`, `run_notes`.

Key design choice: the model reads text, code does the maths. The model marks each posting relevant or not and lists its skills. Code then computes counts, medians, quartiles, employer ranks and confidence tags. The brief writer receives the finished facts and may only reword them. If its text contains a number that is not in the facts, that sentence is replaced with the computed one. This is why each number in the brief traces back to counted postings.

Routing is done by conditional edges: clarify or skip, and enough postings or broaden (max 2 rounds, then continue and say so).

## Human-in-the-loop

`ask_user` calls `interrupt()` with 1 to 3 questions. The run is saved by `MemorySaver` under a `thread_id`. The caller resumes with `Command(resume=answers)` on that thread. The graph returns to `clarify_check`, which reads the answers and decides again. After 2 rounds it stops asking and records an assumption, so a vague answer cannot trap the user. An optional second pause lets the user approve or edit the search plan before any API call.

## Failure modes

- Adzuna returns only short description snippets. Skills are read from a few hundred characters, so skill counts are lower than reality and favour jobs with longer snippets.
- The hiring outlook uses demand data only. It cannot see candidate supply, so "Favourable" or "Hard to fill" is a judgement from posting volume, employer spread and pay, not a measurement.
- Disclosed pay is a biased sample. Employers who publish pay differ from those who do not. Pay findings are capped at Medium confidence when under 30% of postings disclose pay.
- Relevance starts with a title word match. A relevant job with an unusual title that shares few words with the plan is missed. The broaden step reduces this but does not remove it.
- A broadened search changes the question. Widening a city to its country can make the numbers describe a different market. The brief lists each widening as an assumption.
- Paused runs live in memory. A server restart loses them.
- Remote or on-site cannot be filtered in Adzuna.
- [Add here what you actually saw in your two live runs: wrong skills, odd titles, thin salary data.]

## What's next

- Fetch full job text with a source that allows it, to fix the snippet problem.
- Add a Postgres or SQLite checkpointer so pauses survive restarts.
- Add the long-term memory store for preferences like currency and country.
- Currency conversion with a dated exchange rate.
- Evaluation set: a few roles with hand-counted postings to measure relevance and skill precision.
