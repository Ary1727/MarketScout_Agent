import pytest

from scout.jobs import JobsAPIError
from scout.llm import StructuredOutputError
from scout.models import BatchAnalysis, BriefNarrative, ClarifyDecision, InsightText, MarketBrief, SearchPlan
from scout.runner import ScoutRun

from conftest import FakeClient


def run_clear(graph, role="Data Analyst", location="Bangalore"):
    return ScoutRun(graph).start({"role": role, "location": location})


def test_clear_request_skips_pause(fake_llm, make_graph_for):
    graph, client = make_graph_for(fake_llm)
    step = run_clear(graph)
    assert step.status == "done"
    brief = MarketBrief.model_validate(step.values["brief"])
    assert brief.status == "ok"
    assert brief.run_notes.questions_and_answers == []
    assert brief.run_notes.search_rounds == 1
    assert brief.hiring_outlook.label == "Competitive"
    assert all(c["country"] == "in" for c in client.calls)
    assert "Talent market brief" in step.values["brief_markdown"]


def test_ambiguous_request_pauses_then_resumes_on_same_thread(fake_llm, make_graph_for):
    graph, client = make_graph_for(fake_llm)
    run = ScoutRun(graph)
    step = run.start({"role": "Engineer", "location": "Texas"})
    assert step.status == "interrupt"
    assert step.interrupt["type"] == "clarify"
    assert 1 <= len(step.interrupt["questions"]) <= 3
    assert client.calls == []
    answers = dict(zip(step.interrupt["questions"], ["software", "Austin"]))
    step = run.resume(answers)
    assert step.status == "done"
    brief = MarketBrief.model_validate(step.values["brief"])
    assert brief.request.role == "Software Engineer"
    assert brief.request.location == "Austin"
    assert len(brief.run_notes.questions_and_answers) == 2
    assert brief.run_notes.questions_and_answers[0]["answer"] == "software"


def test_two_threads_do_not_mix(fake_llm, make_graph_for):
    graph, _ = make_graph_for(fake_llm)
    a, b = ScoutRun(graph), ScoutRun(graph)
    sa = a.start({"role": "Engineer", "location": "Texas"})
    sb = b.start({"role": "Data Analyst", "location": "Bangalore"})
    assert sa.status == "interrupt" and sb.status == "done"
    assert a.resume(["software", "Austin"]).status == "done"


def test_single_string_answer_is_accepted(fake_llm, make_graph_for):
    graph, _ = make_graph_for(fake_llm)
    run = ScoutRun(graph)
    run.start({"role": "Engineer", "location": "Texas"})
    step = run.resume("software engineer in Austin")
    assert step.status == "done"
    assert step.values["brief"]["request"]["location"] == "Austin"


def test_vague_answers_are_bounded_to_two_rounds(fake_llm, make_graph_for):
    from scout.models import HiringRequest

    fake_llm.handlers[ClarifyDecision] = lambda p: ClarifyDecision(
        is_clear=False,
        questions=["What exactly do you mean?"],
        request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
    )
    graph, _ = make_graph_for(fake_llm)
    run = ScoutRun(graph)
    step = run.start({"role": "Engineer", "location": "Texas"})
    pauses = 0
    while step.status == "interrupt":
        pauses += 1
        step = run.resume("whatever")
    assert pauses == 2
    brief = MarketBrief.model_validate(step.values["brief"])
    assert any("unclear" in a for a in brief.run_notes.assumptions)


def test_missing_country_forces_a_question(fake_llm, make_graph_for):
    from scout.models import HiringRequest

    fake_llm.handlers[ClarifyDecision] = lambda p: ClarifyDecision(
        is_clear=True, request=HiringRequest(role="Nurse", location="Springfield")
    )
    graph, _ = make_graph_for(fake_llm)
    step = ScoutRun(graph).start({"role": "Nurse", "location": "Springfield"})
    assert step.status == "interrupt"
    assert "country" in step.interrupt["questions"][0].lower()


def test_enough_postings_means_single_search_round(fake_llm, make_graph_for):
    graph, client = make_graph_for(fake_llm, FakeClient(per_title=40))
    step = run_clear(graph)
    assert step.values["search_rounds"] == 1
    assert fake_llm.count(SearchPlan) == 1


def test_too_few_postings_broadens_at_most_twice_then_continues(fake_llm, make_graph_for):
    client = FakeClient(per_title=5)
    graph, _ = make_graph_for(fake_llm, client)
    step = run_clear(graph)
    assert step.status == "done"
    assert step.values["search_rounds"] == 3
    brief = MarketBrief.model_validate(step.values["brief"])
    assert any("only" in w and "title-matching" in w for w in brief.run_notes.warnings)
    assert sum("broadened" in a for a in brief.run_notes.assumptions) == 2
    days = [c["days"] for c in client.calls]
    assert max(days) > min(days)
    assert not any(i.confidence == "High" for i in brief.insights)


def test_more_than_200_postings_are_batched_and_merged(fake_llm, make_graph_for):
    client = FakeClient(per_title=250)
    graph, _ = make_graph_for(fake_llm, client)
    step = run_clear(graph)
    brief = MarketBrief.model_validate(step.values["brief"])
    assert fake_llm.count(BatchAnalysis) >= 13
    assert brief.run_notes.postings_analysed > 200
    assert step.values["metrics"]["n_relevant"] == brief.run_notes.postings_analysed
    top = step.values["metrics"]["skills"][0]
    assert top["count"] <= step.values["metrics"]["n_relevant"]


def test_skills_are_counted_once_per_posting_and_spellings_merge(fake_llm, make_graph_for):
    def batch(p):
        from scout.models import PostingAnalysis

        return BatchAnalysis(
            items=[
                PostingAnalysis(id=post["id"], relevant=True, skills=["Postgres", "PostgreSQL", "postgres", "SQL"])
                for post in p["postings"]
            ]
        )

    fake_llm.handlers[BatchAnalysis] = batch
    graph, _ = make_graph_for(fake_llm, FakeClient(per_title=30))
    step = run_clear(graph)
    skills = {s["skill"]: s["count"] for s in step.values["metrics"]["skills"]}
    n = step.values["metrics"]["n_relevant"]
    assert skills["PostgreSQL"] == n
    assert skills["SQL"] == n
    assert len(skills) == 2


def test_invented_numbers_in_llm_text_are_replaced(fake_llm, make_graph_for):
    def brief(p):
        facts = p["facts"]
        return BriefNarrative(
            summary="The market has 99999 postings and pays 5,000,000.",
            insights=[InsightText(fact_id=f["id"], text="Totally 424242 postings.") for f in facts],
            recommended_title="Made Up Title",
            outlook="Hard to fill",
            outlook_reason="Because 777 reasons.",
        )

    fake_llm.handlers[BriefNarrative] = brief
    graph, _ = make_graph_for(fake_llm)
    step = run_clear(graph)
    text = step.values["brief_markdown"]
    for bad in ("99999", "424242", "777", "Made Up Title"):
        assert bad not in text
    assert step.values["brief"]["hiring_outlook"]["label"] == "Hard to fill"


def test_confidence_and_counts_come_from_code_not_llm(fake_llm, make_graph_for):
    graph, _ = make_graph_for(fake_llm, FakeClient(per_title=40))
    brief = MarketBrief.model_validate(run_clear(graph).values["brief"])
    demand = next(i for i in brief.insights if i.id == "demand")
    assert demand.n_postings == brief.run_notes.postings_analysed
    assert demand.confidence == "High"
    salary = next(i for i in brief.insights if i.id == "salary")
    assert salary.n_postings < demand.n_postings


def test_no_salary_data_is_reported_not_invented(fake_llm, make_graph_for):
    graph, _ = make_graph_for(fake_llm, FakeClient(per_title=40, salary_every=0))
    brief = MarketBrief.model_validate(run_clear(graph).values["brief"])
    assert brief.recommendations.salary_band is None
    salary = next(i for i in brief.insights if i.id == "salary")
    assert salary.confidence == "Low" and salary.n_postings == 0


def test_fatal_api_error_gives_clean_insufficient_data_brief(fake_llm, make_graph_for):
    client = FakeClient(error=JobsAPIError("jobs API rejected the request with HTTP 401", fatal=True))
    graph, _ = make_graph_for(fake_llm, client)
    step = run_clear(graph)
    brief = MarketBrief.model_validate(step.values["brief"])
    assert brief.status == "insufficient_data"
    assert brief.hiring_outlook is None
    assert brief.run_notes.warnings
    assert step.values["search_rounds"] == 1


def test_transient_api_failure_mid_run_keeps_partial_data(fake_llm, make_graph_for):
    client = FakeClient(per_title=100, fail_after_calls=1)
    graph, _ = make_graph_for(fake_llm, client)
    step = run_clear(graph)
    brief = MarketBrief.model_validate(step.values["brief"])
    assert brief.status == "ok"
    assert brief.run_notes.postings_fetched >= 50
    assert brief.run_notes.warnings


def test_batch_failure_splits_and_recovers(fake_llm, make_graph_for):
    original = fake_llm.handlers[BatchAnalysis]

    def flaky(p):
        if len(p["postings"]) > 10:
            return StructuredOutputError("bad json")
        return original(p)

    fake_llm.handlers[BatchAnalysis] = flaky
    graph, _ = make_graph_for(fake_llm, FakeClient(per_title=40))
    step = run_clear(graph)
    assert step.values["metrics"]["n_failed"] == 0
    assert step.values["metrics"]["n_relevant"] > 0


def test_batch_total_failure_is_reported(fake_llm, make_graph_for):
    fake_llm.handlers[BatchAnalysis] = lambda p: StructuredOutputError("bad json")
    graph, _ = make_graph_for(fake_llm, FakeClient(per_title=30))
    brief = MarketBrief.model_validate(run_clear(graph).values["brief"])
    assert brief.status == "insufficient_data"
    assert any("could not be analysed" in w for w in brief.run_notes.warnings)


def test_brief_writer_failure_falls_back_to_templates(fake_llm, make_graph_for):
    fake_llm.handlers[BriefNarrative] = lambda p: StructuredOutputError("down")
    graph, _ = make_graph_for(fake_llm)
    brief = MarketBrief.model_validate(run_clear(graph).values["brief"])
    assert brief.status == "ok"
    assert brief.hiring_outlook.label == "Competitive"
    assert any("template" in w for w in brief.run_notes.warnings)


def test_model_without_tool_calls_uses_direct_fallback(fake_llm, make_graph_for):
    fake_llm.skip_tool_calls = True
    graph, client = make_graph_for(fake_llm)
    step = run_clear(graph)
    assert step.values["brief"]["status"] == "ok"
    assert client.calls
    assert any("no tool calls" in e for e in step.values["brief"]["run_notes"]["events"])


def test_duplicates_across_variants_are_removed(fake_llm, make_graph_for):
    from scout.analysis import posting_key

    assert posting_key("Data Analyst", "Acme Pvt Ltd", "Pune") == posting_key("data analyst ", "ACME Private Limited", "pune")


def test_plan_approval_pause_with_edit(fake_llm, make_graph_for):
    graph, client = make_graph_for(fake_llm, approve=True)
    run = ScoutRun(graph)
    step = run.start({"role": "Data Analyst", "location": "Bangalore"})
    assert step.status == "interrupt" and step.interrupt["type"] == "approve_plan"
    assert client.calls == []
    step = run.resume({"plan": {"max_days_old": 7, "title_variants": ["Data Analyst", "BI Analyst"]}})
    assert step.status == "done"
    assert {c["days"] for c in client.calls} == {7}
    assert {c["what"] for c in client.calls} == {"Data Analyst", "BI Analyst"}


def test_plan_approval_plain_yes(fake_llm, make_graph_for):
    graph, client = make_graph_for(fake_llm, approve=True)
    run = ScoutRun(graph)
    run.start({"role": "Data Analyst", "location": "Bangalore"})
    assert run.resume(True).status == "done"


def test_invalid_plan_edit_keeps_original(fake_llm, make_graph_for):
    graph, client = make_graph_for(fake_llm, approve=True)
    run = ScoutRun(graph)
    run.start({"role": "Data Analyst", "location": "Bangalore"})
    step = run.resume({"plan": {"country_code": "zz"}})
    assert step.status == "done"
    assert {c["country"] for c in client.calls} == {"in"}
    assert any("invalid" in w for w in step.values["brief"]["run_notes"]["warnings"])


def test_empty_role_and_location_ask_for_both(fake_llm, make_graph_for):
    from scout.models import HiringRequest

    fake_llm.handlers[ClarifyDecision] = lambda p: ClarifyDecision(is_clear=True, request=HiringRequest())
    graph, _ = make_graph_for(fake_llm)
    step = ScoutRun(graph).start({"role": "", "location": ""})
    assert step.status == "interrupt"
    assert len(step.interrupt["questions"]) >= 2


def test_clarify_model_failure_does_not_crash(fake_llm, make_graph_for):
    fake_llm.handlers[ClarifyDecision] = lambda p: StructuredOutputError("down")
    graph, _ = make_graph_for(fake_llm)
    step = ScoutRun(graph).start({"role": "Data Analyst", "location": "Bangalore"})
    assert step.status == "interrupt"
