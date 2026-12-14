from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt
from pydantic import ValidationError

from . import config
from .analysis import (
    allowed_numbers,
    build_facts,
    build_metrics,
    is_title_relevant,
    numbers_ok,
)
from .llm import LLM, StructuredOutputError, dumps
from .models import (
    BatchAnalysis,
    BriefNarrative,
    ClarifyDecision,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
)
from .prompts import (
    ANALYSE_SYSTEM,
    BRIEF_SYSTEM,
    BROADEN_SYSTEM,
    CLARIFY_SYSTEM,
    FETCH_SYSTEM,
    PLAN_SYSTEM,
)
from .render import to_markdown

SENIORITY_WORDS = {"senior", "junior", "lead", "principal", "staff", "sr", "jr", "head"}


def _dedupe(items):
    seen, out = set(), []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _fill(new: HiringRequest, old: HiringRequest) -> HiringRequest:
    data = new.model_dump()
    for key, value in old.model_dump().items():
        if not data.get(key) and value:
            data[key] = value
    return HiringRequest.model_validate(data)


def normalise_answers(questions: list[str], response) -> list[dict]:
    if isinstance(response, dict):
        return [
            {"question": q, "answer": str(response.get(q, response.get(str(i), ""))).strip()}
            for i, q in enumerate(questions)
        ]
    if isinstance(response, (list, tuple)):
        padded = list(response) + [""] * (len(questions) - len(response))
        return [{"question": q, "answer": str(a).strip()} for q, a in zip(questions, padded)]
    return [{"question": " / ".join(questions), "answer": str(response or "").strip()}]


class ScoutNodes:
    def __init__(self, llm: LLM, search_tool):
        self.llm = llm
        self.tool = search_tool

    def intake(self, state):
        raw = state.get("raw_request") or {}
        try:
            req = HiringRequest.model_validate(
                {k: (v or None) if k not in ("role", "location") else (v or "") for k, v in raw.items()
                 if k in HiringRequest.model_fields}
            )
        except ValidationError:
            req = HiringRequest(role=str(raw.get("role", "")), location=str(raw.get("location", "")))
        return {
            "request": req.model_dump(),
            "clarify_rounds": 0,
            "search_rounds": 0,
            "run_notes": [f"Request received: role='{req.role}', location='{req.location}'"],
        }

    def clarify_check(self, state):
        req = HiringRequest.model_validate(state["request"])
        rounds = state.get("clarify_rounds", 0)
        notes, assumptions = [], []
        payload = {"request": req.model_dump(), "answers_so_far": state.get("qa", []), "round": rounds}
        try:
            decision = self.llm.structured(ClarifyDecision, CLARIFY_SYSTEM, dumps(payload))
        except StructuredOutputError:
            decision = ClarifyDecision(is_clear=True, questions=[], request=req)
            notes.append("WARNING: clarify check failed, used rule-based checks only")
        merged = _fill(decision.request, req)
        questions = list(decision.questions)
        clear = decision.is_clear
        if not merged.role:
            questions.insert(0, "Which job role should we research?")
            clear = False
        if not merged.location:
            questions.append("Which city, region or country is the hiring in?")
            clear = False
        if merged.location and not merged.country_code:
            if rounds < config.MAX_CLARIFY_ROUNDS:
                questions.append(f"Which country is '{merged.location}' in?")
                clear = False
            else:
                data = merged.model_dump()
                data["country_code"] = config.DEFAULT_COUNTRY
                merged = HiringRequest.model_validate(data)
                assumptions.append(
                    f"Country was not given, so '{config.DEFAULT_COUNTRY}' was assumed"
                )
        if not clear and not questions:
            clear = True
        questions = _dedupe(questions)[:3]
        if rounds >= config.MAX_CLARIFY_ROUNDS:
            clear = True
            if questions:
                assumptions.append("Some details stayed unclear after two rounds; best guess used")
            questions = []
        if merged.country_code and not merged.currency:
            data = merged.model_dump()
            data["currency"] = config.SUPPORTED_COUNTRIES[merged.country_code]
            merged = HiringRequest.model_validate(data)
        if not clear:
            notes.append(f"Clarification needed ({len(questions)} questions)")
        return {
            "request": merged.model_dump(),
            "needs_clarification": not clear,
            "questions": questions if not clear else [],
            "assumptions": _dedupe(decision.assumptions + assumptions),
            "run_notes": notes,
        }

    def route_clarify(self, state):
        return "ask_user" if state.get("needs_clarification") else "plan_search"

    def ask_user(self, state):
        questions = state["questions"]
        response = interrupt(
            {"type": "clarify", "questions": questions, "round": state.get("clarify_rounds", 0) + 1}
        )
        qa = normalise_answers(questions, response)
        return {
            "qa": qa,
            "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "run_notes": [f"User answered {len(qa)} clarifying question(s)"],
        }

    def plan_search(self, state):
        req = HiringRequest.model_validate(state["request"])
        if not req.role:
            return {
                "plan": {},
                "fetch_fatal": True,
                "run_notes": ["WARNING: no role was given, so no search was run"],
            }
        notes = []
        payload = {"request": req.model_dump(), "answers": state.get("qa", [])}
        try:
            plan = self.llm.structured(SearchPlan, PLAN_SYSTEM, dumps(payload))
        except StructuredOutputError:
            plan = SearchPlan(
                title_variants=[req.role],
                location=req.location,
                country_code=req.country_code or config.DEFAULT_COUNTRY,
            )
            notes.append("WARNING: planning model failed, used a simple default plan")
        data = plan.model_dump()
        if req.country_code:
            data["country_code"] = req.country_code
        if req.role.lower() not in [v.lower() for v in data["title_variants"]]:
            data["title_variants"] = [req.role] + data["title_variants"]
        plan = SearchPlan.model_validate(data)
        notes.append(
            f"Search plan: titles={plan.title_variants}, location='{plan.location}', "
            f"country={plan.country_code}, last {plan.max_days_old} days"
        )
        return {"plan": plan.model_dump(), "run_notes": notes}

    def route_after_plan(self, state):
        return "plan_batches" if state.get("fetch_fatal") else "fetch_postings"

    def route_after_plan_with_approval(self, state):
        return "plan_batches" if state.get("fetch_fatal") else "approve_plan"

    def approve_plan(self, state):
        plan = SearchPlan.model_validate(state["plan"])
        decision = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
        notes = ["Search plan approved by user"]
        if isinstance(decision, dict) and isinstance(decision.get("plan"), dict):
            data = {**plan.model_dump(), **decision["plan"]}
            try:
                plan = SearchPlan.model_validate(data)
                notes = [f"Search plan edited by user: titles={plan.title_variants}, location='{plan.location}'"]
            except ValidationError as exc:
                notes = [f"WARNING: plan edit was invalid ({exc.errors()[0]['msg']}); kept original plan"]
        return {"plan": plan.model_dump(), "run_notes": notes}

    def _run_tool(self, call: dict) -> ToolMessage:
        try:
            return self.tool.invoke(
                {"name": call["name"], "args": call.get("args", {}), "id": call["id"], "type": "tool_call"}
            )
        except Exception as exc:
            return ToolMessage(
                content=f"ERROR: tool call failed: {str(exc)[:200]}",
                tool_call_id=call["id"],
                artifact=[],
            )

    def fetch_postings(self, state):
        plan = SearchPlan.model_validate(state["plan"])
        round_no = state.get("search_rounds", 0) + 1
        model = self.llm.tool_model([self.tool])
        messages = [
            SystemMessage(content=FETCH_SYSTEM),
            HumanMessage(content=dumps({"plan": plan.model_dump(), "round": round_no})),
        ]
        collected, errors, calls, fatal = {}, [], 0, False
        for _ in range(config.MAX_TOOL_ROUNDS):
            try:
                ai = model.invoke(messages)
            except Exception as exc:
                errors.append(f"model call failed during fetch: {str(exc)[:150]}")
                break
            messages.append(ai)
            tool_calls = getattr(ai, "tool_calls", None) or []
            if not tool_calls:
                break
            for call in tool_calls:
                if calls >= config.MAX_TOOL_CALLS:
                    messages.append(
                        ToolMessage(content="ERROR: tool call budget used up", tool_call_id=call["id"])
                    )
                    continue
                calls += 1
                msg = self._run_tool(call)
                for posting in msg.artifact or []:
                    collected.setdefault(posting["key"], posting)
                content = str(msg.content)
                if content.startswith("ERROR"):
                    errors.append(content[:200])
                    fatal = fatal or "(fatal)" in content
                messages.append(ToolMessage(content=content, tool_call_id=call["id"]))
        notes = []
        if calls == 0:
            notes.append("Model made no tool calls; searched each title variant directly")
            for title in plan.title_variants[:4]:
                msg = self._run_tool(
                    {
                        "name": self.tool.name,
                        "id": f"fallback-{title}",
                        "args": {
                            "title": title,
                            "location": plan.location,
                            "country_code": plan.country_code,
                            "max_days_old": plan.max_days_old,
                            "pages": 2,
                        },
                    }
                )
                for posting in msg.artifact or []:
                    collected.setdefault(posting["key"], posting)
                content = str(msg.content)
                if content.startswith("ERROR"):
                    errors.append(content[:200])
                    fatal = fatal or "(fatal)" in content
        new_total = len(set(collected) - set(state.get("postings", {})))
        notes.append(
            f"Fetch round {round_no}: {calls or len(plan.title_variants[:4])} search call(s), "
            f"{new_total} new unique posting(s)"
        )
        if errors:
            notes.append(f"WARNING: {len(errors)} jobs API error(s) in round {round_no}")
        return {
            "postings": collected,
            "fetch_errors": errors,
            "fetch_fatal": fatal and not collected and not state.get("postings"),
            "search_rounds": round_no,
            "run_notes": notes,
        }

    def _relevant(self, state) -> list[dict]:
        plan = state.get("plan") or {}
        variants = plan.get("title_variants") or [state["request"]["role"]]
        return [p for p in state.get("postings", {}).values() if is_title_relevant(p["title"], variants)]

    def route_enough(self, state):
        if state.get("fetch_fatal"):
            return "plan_batches"
        broadened = state.get("search_rounds", 1) - 1
        if len(self._relevant(state)) >= config.MIN_POSTINGS or broadened >= config.MAX_BROADEN:
            return "plan_batches"
        return "broaden_search"

    def broaden_search(self, state):
        prev = SearchPlan.model_validate(state["plan"])
        req = HiringRequest.model_validate(state["request"])
        round_no = state.get("search_rounds", 1)
        found = len(self._relevant(state))
        payload = {
            "request": req.model_dump(),
            "previous_plan": prev.model_dump(),
            "relevant_postings_found": found,
            "wanted_at_least": config.MIN_POSTINGS,
            "broaden_round": round_no,
        }
        try:
            plan = self.llm.structured(SearchPlan, BROADEN_SYSTEM, dumps(payload))
            data = plan.model_dump()
        except StructuredOutputError:
            data = prev.model_dump()
        data["country_code"] = prev.country_code
        data["max_days_old"] = max(data["max_days_old"], min(prev.max_days_old * 2, 180))
        variants = _dedupe(data["title_variants"] + prev.title_variants)
        stripped = [
            " ".join(w for w in v.split() if w.lower() not in SENIORITY_WORDS) for v in prev.title_variants
        ]
        data["title_variants"] = _dedupe(variants + [s for s in stripped if s])[:6]
        if round_no >= 2 and data["location"] == prev.location and prev.location:
            data["location"] = ""
        plan = SearchPlan.model_validate(data)
        widened = []
        if plan.max_days_old > prev.max_days_old:
            widened.append(f"date range {prev.max_days_old}->{plan.max_days_old} days")
        if plan.location != prev.location:
            widened.append(f"location '{prev.location}'->'{plan.location or plan.country_code}'")
        if set(plan.title_variants) != set(prev.title_variants):
            widened.append("more title variants")
        text = f"Search broadened (round {round_no}): " + (", ".join(widened) or "no change possible")
        return {"plan": plan.model_dump(), "assumptions": [text], "run_notes": [text]}

    def plan_batches(self, state):
        relevant = self._relevant(state)
        relevant.sort(key=lambda p: p.get("created") or "", reverse=True)
        notes = []
        if len(relevant) > config.MAX_ANALYSED:
            notes.append(
                f"WARNING: {len(relevant)} relevant postings found; analysed the newest {config.MAX_ANALYSED}"
            )
            relevant = relevant[: config.MAX_ANALYSED]
        if state.get("fetch_fatal"):
            notes.append("WARNING: the jobs API could not be used, so there is nothing to analyse")
        elif len(relevant) < config.MIN_POSTINGS:
            notes.append(
                f"WARNING: only {len(relevant)} title-matching postings after "
                f"{state.get('search_rounds', 0)} search round(s); continued with what was found"
            )
        compact = [
            {
                "id": p["key"],
                "title": p["title"],
                "company": p["company"],
                "location": p["location"],
                "description": p["description"][:900],
            }
            for p in relevant
        ]
        size = config.BATCH_SIZE
        batches = [compact[i : i + size] for i in range(0, len(compact), size)]
        notes.append(f"{len(compact)} postings split into {len(batches)} batch(es) of up to {size}")
        return {"batches": batches, "run_notes": notes}

    def fan_out(self, state):
        batches = state.get("batches") or []
        if not batches:
            return "aggregate"
        return [
            Send("analyse_batch", {"batch": b, "request": state["request"], "index": i})
            for i, b in enumerate(batches)
        ]

    def _analyse(self, batch: list[dict], request: dict, depth: int):
        payload = {
            "requested_role": request.get("role"),
            "seniority": request.get("seniority"),
            "location": request.get("location"),
            "postings": batch,
        }
        try:
            result = self.llm.structured(BatchAnalysis, ANALYSE_SYSTEM, dumps(payload))
        except StructuredOutputError:
            if depth < 2 and len(batch) > 1:
                mid = len(batch) // 2
                a_items, a_failed = self._analyse(batch[:mid], request, depth + 1)
                b_items, b_failed = self._analyse(batch[mid:], request, depth + 1)
                return a_items + b_items, a_failed + b_failed
            return [], [p["id"] for p in batch]
        valid = {p["id"] for p in batch}
        items = {}
        for it in result.items:
            if it.id in valid and it.id not in items:
                items[it.id] = {"id": it.id, "relevant": it.relevant, "skills": list(it.skills)}
        missing = [p for p in batch if p["id"] not in items]
        failed = []
        if missing:
            if depth < 2:
                more, failed = self._analyse(missing, request, depth + 1)
                for it in more:
                    items.setdefault(it["id"], it)
            else:
                failed = [p["id"] for p in missing]
        return list(items.values()), failed

    def analyse_batch(self, payload):
        items, failed = self._analyse(payload["batch"], payload["request"], 0)
        note = f"Batch {payload['index'] + 1}: analysed {len(items)} of {len(payload['batch'])} postings"
        if failed:
            note = "WARNING: " + note + f" ({len(failed)} could not be analysed)"
        return {"batch_results": [{"items": items, "failed_ids": failed}], "run_notes": [note]}

    def aggregate(self, state):
        results = state.get("batch_results", [])
        items = [it for r in results for it in r["items"]]
        failed = sum(len(r["failed_ids"]) for r in results)
        postings = state.get("postings", {})
        relevant_items = [it for it in items if it["relevant"] and it["id"] in postings]
        relevant = [postings[it["id"]] for it in relevant_items]
        req = HiringRequest.model_validate(state["request"])
        plan_cc = (state.get("plan") or {}).get("country_code") or req.country_code
        currency = config.SUPPORTED_COUNTRIES.get(plan_cc, req.currency or "")
        metrics = build_metrics(
            relevant,
            relevant_items,
            n_fetched=len(postings),
            n_title_relevant=sum(len(b) for b in state.get("batches", [])),
            currency=currency,
        )
        metrics["n_analysed"] = len(items)
        metrics["n_failed"] = failed
        notes = [
            f"Analysed {len(items)} postings; {len(relevant)} confirmed relevant, "
            f"{len(items) - len(relevant_items)} dropped as not relevant"
        ]
        assumptions = []
        if failed:
            notes.append(f"WARNING: {failed} posting(s) could not be analysed and were left out")
        if req.currency and currency and req.currency.upper() != currency.upper():
            assumptions.append(
                f"Requested currency {req.currency} but postings are in {currency}; no conversion was applied"
            )
        sal = metrics["salary"]
        if sal["n_assumed_hourly"]:
            assumptions.append(
                f"{sal['n_assumed_hourly']} salary value(s) of 300 or less were treated as hourly rates and annualised at 2080 hours"
            )
        if sal["n_outliers_dropped"]:
            assumptions.append(f"{sal['n_outliers_dropped']} extreme salary value(s) were excluded as outliers")
        return {"metrics": metrics, "assumptions": assumptions, "run_notes": notes}

    def _run_notes(self, state, metrics) -> RunNotes:
        notes = state.get("run_notes", [])
        warnings = _dedupe(state.get("fetch_errors", []) + [n[9:] for n in notes if n.startswith("WARNING: ")])
        return RunNotes(
            questions_and_answers=state.get("qa", []),
            postings_fetched=metrics.get("n_fetched", len(state.get("postings", {}))),
            postings_analysed=metrics.get("n_relevant", 0),
            search_rounds=state.get("search_rounds", 0),
            assumptions=_dedupe(state.get("assumptions", [])),
            warnings=warnings,
            events=[n for n in notes if not n.startswith("WARNING: ")],
        )

    def write_brief(self, state):
        req = HiringRequest.model_validate(state["request"])
        metrics = state.get("metrics") or build_metrics([], [], len(state.get("postings", {})), 0, "")
        run_notes = self._run_notes(state, metrics)
        where = req.location or "the requested location"
        if metrics["n_relevant"] == 0:
            brief = MarketBrief(
                status="insufficient_data",
                request=req,
                summary=(
                    f"No usable postings were found for {req.role or 'the requested role'} in {where}, "
                    "so no market view is given. See the run notes for what was tried."
                ),
                insights=[],
                recommendations=Recommendations(job_title=req.role, salary_band=None, lead_skills=[]),
                hiring_outlook=None,
                run_notes=run_notes,
            )
            return {"brief": brief.model_dump(), "brief_markdown": to_markdown(brief)}
        facts = build_facts(metrics)
        allowed = allowed_numbers(facts, metrics)
        narrative = None
        payload = {"request": req.model_dump(), "facts": facts, "titles": metrics["titles"]}
        try:
            narrative = self.llm.structured(BriefNarrative, BRIEF_SYSTEM, dumps(payload))
        except StructuredOutputError:
            run_notes.warnings.append("Brief wording model failed; wording is template based")
        texts = {i.fact_id: i.text for i in narrative.insights} if narrative else {}
        insights = []
        for f in facts:
            text = texts.get(f["id"], "")
            if not text or len(text) > 400 or not numbers_ok(text, allowed):
                text = f["statement"]
            insights.append(
                Insight(id=f["id"], text=text, confidence=f["confidence"], n_postings=f["n"])
            )
        n = metrics["n_relevant"]
        summary = narrative.summary if narrative else ""
        if not summary or not numbers_ok(summary, allowed):
            summary = (
                f"We found {n} relevant postings for {req.role} in {where} "
                f"from {metrics['n_employers']} employers. See the insights for pay and skills."
            )
        titles = [t["title"] for t in metrics["titles"]]
        title = narrative.recommended_title if narrative else ""
        if title.lower() not in [t.lower() for t in titles]:
            title = titles[0] if titles else req.role
        label, reason = "Competitive", (
            f"Based on demand data only ({n} postings); the wording model was unavailable, "
            "so this label is a default."
        )
        if narrative:
            label = narrative.outlook
            reason = narrative.outlook_reason
            if not numbers_ok(reason, allowed) or len(reason) > 300:
                reason = f"Judged from demand-side posting data only ({n} postings)."
        sal = metrics["salary"]
        band = None
        if sal["median"] is not None:
            band = SalaryBand(
                currency=sal["currency"],
                low=sal["p25"] if sal["p25"] is not None else sal["min"],
                median=sal["median"],
                high=sal["p75"] if sal["p75"] is not None else sal["max"],
                n_postings=sal["n_disclosed"],
            )
        brief = MarketBrief(
            status="ok",
            request=req,
            summary=summary,
            insights=insights,
            recommendations=Recommendations(
                job_title=title,
                salary_band=band,
                lead_skills=[s["skill"] for s in metrics["skills"][:6]],
            ),
            hiring_outlook=HiringOutlook(label=label, reason=reason),
            run_notes=run_notes,
        )
        return {"brief": brief.model_dump(), "brief_markdown": to_markdown(brief)}
