import json
import threading
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

from scout.graph import build_graph
from scout.jobs import JobsAPIError, make_search_tool
from scout.llm import StructuredOutputError
from scout.models import (
    BatchAnalysis,
    BriefNarrative,
    ClarifyDecision,
    HiringRequest,
    InsightText,
    PostingAnalysis,
    SearchPlan,
)

SKILL_POOL = ["Python", "SQL", "Excel", "Tableau", "Power BI", "Postgres", "Statistics", "AWS"]


def make_result(i: int, title: str, company: str | None = None, salary: tuple | None = None, predicted: str = "0"):
    created = (datetime.now(timezone.utc) - timedelta(days=i % 20)).isoformat()
    skills = [SKILL_POOL[(i + k) % len(SKILL_POOL)] for k in range(3)]
    raw = {
        "id": f"id-{title}-{i}",
        "title": f"<strong>{title}</strong>",
        "company": {"display_name": company or f"Company {i % 37} Pvt Ltd"},
        "location": {"display_name": f"City {i}"},
        "description": f"Role needs {', '.join(skills)} and good judgement. SKILLS:{'|'.join(skills)}",
        "created": created,
        "redirect_url": f"https://example.test/{i}",
        "salary_is_predicted": predicted,
    }
    if salary:
        raw["salary_min"], raw["salary_max"] = salary
    return raw


class FakeClient:
    def __init__(self, per_title=40, error=None, salary_every=2, fail_after_calls=None):
        self.per_title = per_title
        self.error = error
        self.salary_every = salary_every
        self.calls = []
        self.fail_after_calls = fail_after_calls
        self.lock = threading.Lock()

    def search(self, country, what, where, max_days_old, page=1, per_page=50):
        with self.lock:
            self.calls.append(
                {"country": country, "what": what, "where": where, "days": max_days_old, "page": page}
            )
            n_calls = len(self.calls)
        if self.error is not None:
            raise self.error
        if self.fail_after_calls is not None and n_calls > self.fail_after_calls:
            raise JobsAPIError("HTTP 429 after retries")
        total = self.per_title * (2 if max_days_old > 30 else 1)
        start = (page - 1) * per_page
        results = []
        for i in range(start, min(start + per_page, total)):
            salary = (900000 + i * 1000, 1300000 + i * 1000) if self.salary_every and i % self.salary_every == 0 else None
            results.append(make_result(i, what, salary=salary))
        return {"count": total, "results": results}


class FakeToolModel:
    def __init__(self, tools, skip_calls=False):
        self.tools = tools
        self.skip_calls = skip_calls
        self.turn = 0

    def invoke(self, messages):
        self.turn += 1
        if self.skip_calls or any(getattr(m, "type", "") == "tool" for m in messages):
            return AIMessage(content="DONE")
        plan = json.loads(messages[1].content)["plan"]
        calls = [
            {
                "name": "search_jobs",
                "args": {
                    "title": t,
                    "location": plan["location"],
                    "country_code": plan["country_code"],
                    "max_days_old": plan["max_days_old"],
                    "pages": 5,
                },
                "id": f"call-{i}",
                "type": "tool_call",
            }
            for i, t in enumerate(plan["title_variants"])
        ]
        return AIMessage(content="", tool_calls=calls)


class FakeLLM:
    def __init__(self):
        self.handlers = {}
        self.calls = []
        self.skip_tool_calls = False
        self.lock = threading.Lock()
        self.handlers[ClarifyDecision] = self.default_clarify
        self.handlers[SearchPlan] = self.default_plan
        self.handlers[BatchAnalysis] = self.default_batch
        self.handlers[BriefNarrative] = self.default_brief

    def structured(self, schema, system, human):
        payload = json.loads(human)
        with self.lock:
            self.calls.append((schema, payload))
        result = self.handlers[schema](payload)
        if isinstance(result, Exception):
            raise result
        return result

    def tool_model(self, tools):
        return FakeToolModel(tools, self.skip_tool_calls)

    def count(self, schema):
        return sum(1 for s, _ in self.calls if s is schema)

    @staticmethod
    def default_clarify(p):
        req = HiringRequest.model_validate(p["request"])
        answers = p["answers_so_far"]
        if req.role.lower() == "engineer" and not answers:
            return ClarifyDecision(
                is_clear=False,
                questions=["Which kind of engineer (software, civil, mechanical)?", "Which city in Texas, or the whole state?"],
                request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
            )
        if answers:
            joined = " ".join(a["answer"] for a in answers).lower()
            role = "Software Engineer" if "software" in joined else req.role
            location = "Austin" if "austin" in joined else req.location
            return ClarifyDecision(is_clear=True, request=HiringRequest(role=role, location=location, country_code="us"))
        code = "in" if "bangalore" in req.location.lower() else "us"
        return ClarifyDecision(is_clear=True, request=req.model_copy(update={"country_code": code}))

    @staticmethod
    def default_plan(p):
        req = p["request"]
        return SearchPlan(
            title_variants=[req["role"], f"{req['role']} II"],
            location=req["location"],
            country_code=req["country_code"] or "us",
            max_days_old=30,
            target_postings=150,
            rationale="test plan",
        )

    @staticmethod
    def default_batch(p):
        items = []
        for post in p["postings"]:
            desc = post["description"]
            skills = desc.split("SKILLS:")[-1].split("|") if "SKILLS:" in desc else []
            items.append(PostingAnalysis(id=post["id"], relevant=True, skills=skills + [skills[0]] if skills else []))
        return BatchAnalysis(items=items)

    @staticmethod
    def default_brief(p):
        facts = p["facts"]
        return BriefNarrative(
            summary=f"The market has {facts[0]['n']} relevant postings.",
            insights=[InsightText(fact_id=f["id"], text=f["statement"]) for f in facts],
            recommended_title=p["titles"][0]["title"],
            outlook="Competitive",
            outlook_reason=f"Demand-side data only, {facts[0]['n']} postings.",
        )


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def make_graph_for():
    def _make(llm, client=None, approve=False):
        client = client or FakeClient()
        tool = make_search_tool(client)
        return build_graph(llm, tool, require_plan_approval=approve), client

    return _make


@pytest.fixture(autouse=True)
def small_batches(monkeypatch):
    from scout import config

    monkeypatch.setattr(config, "BATCH_SIZE", 40)
    monkeypatch.setattr(config, "MIN_POSTINGS", 25)
