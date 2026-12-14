# Interview notes (for you, not for the repo)

You must be able to explain every line. Read these before the call and run the code once by hand.

## 3 minute demo script

1. (20s) Open `docs/graph.mmd` or the README diagram. Say: two decisions, two pauses, one parallel fan-out.
2. (40s) Open `scout/state.py`. Walk the fields. Point at `Annotated[list, operator.add]` (append-only from parallel nodes) and `merge_postings` (dedupe by key).
3. (40s) Open `scout/nodes.py`: `ask_user` (the `interrupt`), `route_enough` (the retry rule), `fan_out` (the `Send`).
4. (40s) Open `scout/analysis.py`: `build_facts` and `numbers_ok`. Explain "model reads, code counts, wording may not add numbers".
5. (40s) Run `python -m scout --role "Engineer" --location "Texas"`. Answer the questions. Show the brief and the run notes.

## State, field by field

| Field | Why it exists |
|---|---|
| raw_request | What the user typed |
| request | Parsed and updated request (role, location, country_code, ...) |
| clarify_rounds, needs_clarification, questions | Drive the clarify loop and its limit of 2 |
| qa | Questions and answers, appended each round |
| assumptions | Things guessed on vague input, shown in the brief |
| plan | Title variants, location, country, date range |
| search_rounds | How many fetches ran, so the retry limit is enforced |
| postings | Unique postings, keyed by title, company and location hash |
| fetch_errors, fetch_fatal | API problems; fatal means a bad key, so do not retry |
| batches, batch_results | Input and output of the parallel analysis |
| metrics | Every number used in the brief |
| brief, brief_markdown | Final output |
| run_notes | Events and warnings for the run notes |

## Questions they are likely to ask

- Why `interrupt()` and not a loop with `input()`? The graph state is saved by the checkpointer, so a web UI or another process can resume the same run later.
- What happens on resume? The node that called `interrupt()` runs again from its start and `interrupt()` returns the resume value. That is why nothing with side effects sits before it in `ask_user`.
- Why `Send`? Batches are independent, so they run in parallel and their results are merged by an append reducer.
- Why does the model not do the maths? Models miscount and invent numbers. Code is exact and testable.
- What if the model returns bad JSON? One retry with the error message, then the fallback model, then for batches the batch is split in half and tried again. Failures are counted and shown in warnings.
- How are confidence tags set? By posting count (30 and 10), pay findings capped at Medium below 30% disclosure. Know why those numbers: they are judgement calls, not statistics.
- Why is outlook not exact? Data shows demand, not supply.
- What would you change first? Full job text, a persistent checkpointer, an evaluation set.

## Before you submit

- [ ] Create the Adzuna key and an LLM key, fill `.env` (never commit it).
- [ ] `python -m pytest -q` passes on your machine.
- [ ] Run both samples against the live APIs: Data Analyst in Bangalore, Engineer in Texas. Read the briefs. Fix anything wrong.
- [ ] If Adzuna rejects a country code or returns a different shape, fix `jobs.py` and `config.py`.
- [ ] Check model names in `.env` exist on your account.
- [ ] Put your real observed failures in `WRITEUP.md`.
- [ ] Make the repo public. Do not commit the assessment PDF (it is in `.gitignore`).
- [ ] Record the 2 to 3 minute walkthrough. Send repo link, write-up link, video link within 3 days of receiving the assessment.
- [ ] Optional: deploy the Streamlit app (Streamlit Community Cloud works) and add keys as secrets.
