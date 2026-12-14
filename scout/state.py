import operator
from typing import Annotated, TypedDict


def merge_postings(existing: dict | None, new: dict | None) -> dict:
    merged = dict(new or {})
    merged.update(existing or {})
    return merged


class ScoutState(TypedDict, total=False):
    raw_request: dict
    request: dict
    clarify_rounds: int
    needs_clarification: bool
    questions: list[str]
    qa: Annotated[list[dict], operator.add]
    assumptions: Annotated[list[str], operator.add]
    plan: dict
    search_rounds: int
    postings: Annotated[dict, merge_postings]
    fetch_errors: Annotated[list[str], operator.add]
    fetch_fatal: bool
    batches: list[list[dict]]
    batch_results: Annotated[list[dict], operator.add]
    metrics: dict
    brief: dict
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    batch: list[dict]
    request: dict
    index: int
