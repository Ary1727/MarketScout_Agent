from datetime import datetime, timedelta, timezone

import pytest
import requests

from scout.analysis import (
    annual_salary,
    build_facts,
    build_metrics,
    canonical_skill,
    confidence_for,
    is_title_relevant,
    numbers_ok,
    salary_stats,
)
from scout.jobs import AdzunaClient, JobsAPIError, make_search_tool, parse_result


def test_salary_predicted_is_ignored():
    assert annual_salary({"salary_min": 100000, "salary_max": 200000, "salary_is_predicted": True}) == (None, "predicted")


def test_salary_midpoint_and_single_value():
    assert annual_salary({"salary_min": 100000, "salary_max": 200000})[0] == 150000
    assert annual_salary({"salary_min": 120000})[0] == 120000
    assert annual_salary({})[0] is None
    assert annual_salary({"salary_min": 0, "salary_max": 0})[0] is None


def test_hourly_and_other_periods_are_annualised():
    assert annual_salary({"salary_min": 40, "salary_max": 60}) == (104000.0, "assumed_hourly")
    assert annual_salary({"salary_min": 5000, "salary_period": "month"})[0] == 60000
    assert annual_salary({"salary_min": 50, "salary_period": "hour"}) == (104000.0, None)


def test_salary_stats_quartiles_and_outliers():
    posts = [{"salary_min": v, "salary_max": v} for v in (500000, 600000, 700000, 800000, 900000, 5000, 90000000)]
    s = salary_stats(posts + [{}] * 3, "INR")
    assert s["n_outliers_dropped"] == 2
    assert s["n_disclosed"] == 5
    assert s["median"] == 700000
    assert s["p25"] == 600000 and s["p75"] == 800000
    assert s["share_disclosed"] == pytest.approx(0.5)


def test_salary_stats_small_sample_has_no_quartiles():
    s = salary_stats([{"salary_min": 100000}, {"salary_min": 200000}], "USD")
    assert s["p25"] is None and s["median"] == 150000


def test_skill_aliases():
    keys = {canonical_skill(x)[0] for x in ["Postgres", "PostgreSQL", "postgres", "psql"]}
    assert keys == {"postgresql"}
    assert canonical_skill("Microsoft Excel")[1] == "Excel"
    assert canonical_skill("sql")[1] == "SQL"
    assert canonical_skill("") is None
    assert canonical_skill("x" * 80) is None


def test_title_relevance():
    variants = ["Data Analyst", "Business Analyst"]
    assert is_title_relevant("Senior Data Analyst", variants)
    assert is_title_relevant("Data Analysts - Remote", variants)
    assert not is_title_relevant("Truck Driver", variants)
    assert not is_title_relevant("Data Engineer", variants)


def test_confidence_thresholds():
    assert confidence_for(30) == "High"
    assert confidence_for(29) == "Medium"
    assert confidence_for(10) == "Medium"
    assert confidence_for(9) == "Low"
    assert confidence_for(50, share=0.1) == "Medium"
    assert confidence_for(9, share=0.1) == "Low"


def test_number_guard():
    allowed = {"12", "34", "1200000"}
    assert numbers_ok("There are 12 postings, 34% remote", allowed)
    assert not numbers_ok("There are 13 postings", allowed)
    assert numbers_ok("pays 1,200,000", allowed)


def test_facts_reference_only_computed_numbers():
    now = datetime.now(timezone.utc)
    relevant = [
        {"company": f"Co{i % 3}", "title": "Data Analyst", "created": (now - timedelta(days=i)).isoformat(),
         "salary_min": 100000 + i, "salary_max": 100000 + i}
        for i in range(12)
    ]
    items = [{"skills": ["Python", "SQL"]} for _ in relevant]
    metrics = build_metrics(relevant, items, 15, 14, "USD", now)
    facts = build_facts(metrics)
    ids = [f["id"] for f in facts]
    assert ids[:4] == ["demand", "employers", "salary", "disclosure"]
    assert metrics["n_relevant"] == 12 and metrics["n_employers"] == 3
    salary = next(f for f in facts if f["id"] == "salary")
    assert salary["n"] == 12 and salary["confidence"] == "Medium"


class Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class Session:
    def __init__(self, items):
        self.items = list(items)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        item = self.items.pop(0) if len(self.items) > 1 else self.items[0]
        if isinstance(item, Exception):
            raise item
        return item


def client(session, sleeps):
    return AdzunaClient("ID123", "KEY456", session=session, sleep=sleeps.append, max_retries=3)


def test_rate_limit_is_retried_with_retry_after():
    sleeps = []
    s = Session([Resp(429, headers={"Retry-After": "3"}), Resp(429), Resp(200, {"count": 0, "results": []})])
    assert client(s, sleeps).search("in", "x", "y", 30) == {"count": 0, "results": []}
    assert sleeps[0] == 3.0 and len(sleeps) == 2


def test_persistent_server_error_raises_clean_error():
    sleeps = []
    s = Session([Resp(503)])
    with pytest.raises(JobsAPIError) as e:
        client(s, sleeps).search("in", "x", "y", 30)
    assert not e.value.fatal and s.calls == 4


def test_auth_error_is_fatal_and_not_retried():
    s = Session([Resp(401)])
    with pytest.raises(JobsAPIError) as e:
        client(s, []).search("in", "x", "y", 30)
    assert e.value.fatal and s.calls == 1


def test_timeout_is_retried_then_secrets_are_redacted():
    s = Session([requests.Timeout("read timed out url=...app_key=KEY456&app_id=ID123")])
    with pytest.raises(JobsAPIError) as e:
        client(s, []).search("in", "x", "y", 30)
    assert "KEY456" not in str(e.value) and "ID123" not in str(e.value)


def test_tool_returns_error_text_not_exception():
    s = Session([Resp(401)])
    tool = make_search_tool(client(s, []))
    msg = tool.invoke({"name": "search_jobs", "args": {"title": "a", "location": "b", "country_code": "in"}, "id": "1", "type": "tool_call"})
    assert str(msg.content).startswith("ERROR") and "(fatal)" in msg.content and msg.artifact == []


def test_tool_rejects_unknown_country():
    tool = make_search_tool(client(Session([Resp(200, {"results": []})]), []))
    msg = tool.invoke({"name": "search_jobs", "args": {"title": "a", "location": "", "country_code": "zz"}, "id": "1", "type": "tool_call"})
    assert "unsupported" in msg.content


def test_tool_pages_and_parses_adzuna_payload():
    page1 = {"count": 60, "results": [
        {"id": str(i), "title": "<strong>Data</strong> Analyst", "company": {"display_name": "Acme"},
         "location": {"display_name": "Pune"}, "description": "<b>SQL</b>  and Excel", "created": "2026-12-01T00:00:00Z",
         "redirect_url": "u", "salary_min": 100, "salary_max": 200, "salary_is_predicted": "1"}
        for i in range(50)]}
    page2 = {"count": 60, "results": page1["results"][:3]}
    tool = make_search_tool(client(Session([Resp(200, page1), Resp(200, page2)]), []))
    msg = tool.invoke({"name": "search_jobs", "args": {"title": "Data Analyst", "location": "Pune", "country_code": "in", "pages": 3}, "id": "1", "type": "tool_call"})
    assert len(msg.artifact) == 53
    first = msg.artifact[0]
    assert first["title"] == "Data Analyst" and first["description"] == "SQL and Excel"
    assert first["salary_is_predicted"] is True and first["currency"] == "INR"


def test_parse_result_handles_missing_fields():
    p = parse_result({"id": 7}, "us")
    assert p["title"] == "" and p["company"] == "" and p["salary_is_predicted"] is False


def test_bill_of_materials_variants_merge_and_display():
    keys = {canonical_skill(x)[0] for x in ["Bill of Materials (BOM)", "bill of materials bom", "BOM", "Bill of Materials"]}
    assert keys == {"bill of materials"}
    assert canonical_skill("bill of materials bom")[1] == "Bill of Materials"
    assert canonical_skill("3d cad design")[1] == "3d CAD Design"
    assert canonical_skill("land development")[1] == "Land Development"
