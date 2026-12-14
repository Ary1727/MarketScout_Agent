import argparse
import json
import re
import sys
from pathlib import Path

from .graph import make_graph
from .jobs import JobsAPIError
from .llm import ConfigError
from .runner import ScoutRun


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"


def _answer(payload: dict, scripted: list[str]):
    if payload["type"] == "clarify":
        print("\nThe agent needs a few details before it searches:")
        answers = {}
        for q in payload["questions"]:
            print(f"  ? {q}")
            if scripted:
                answers[q] = scripted.pop(0)
                print(f"    > {answers[q]}")
            else:
                answers[q] = input("    > ")
        return answers
    plan = payload["plan"]
    print("\nProposed search plan:")
    print(json.dumps(plan, indent=2))
    reply = scripted.pop(0) if scripted else input("Press Enter to approve, or paste JSON with changes: ")
    if reply.strip().startswith("{"):
        return {"plan": json.loads(reply)}
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="scout", description="Talent Market Scout agent")
    parser.add_argument("--role", required=True)
    parser.add_argument("--location", required=True)
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", choices=["remote", "onsite", "hybrid"])
    parser.add_argument("--currency")
    parser.add_argument("--notes")
    parser.add_argument("--approve-plan", action="store_true", help="pause to approve the search plan")
    parser.add_argument("--answer", action="append", default=[], help="scripted answer, repeatable")
    parser.add_argument("--out", help="folder for brief.json, brief.md, questions.json")
    args = parser.parse_args(argv)

    try:
        graph = make_graph(require_plan_approval=args.approve_plan)
    except (ConfigError, JobsAPIError) as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2

    raw = {
        "role": args.role,
        "location": args.location,
        "seniority": args.seniority,
        "work_mode": args.work_mode,
        "currency": args.currency,
        "notes": args.notes,
    }
    run = ScoutRun(graph)
    asked = []
    step = run.start(raw)
    scripted = list(args.answer)
    while step.status == "interrupt":
        asked.append(step.interrupt)
        step = run.resume(_answer(step.interrupt, scripted))

    brief = step.values["brief"]
    markdown = step.values["brief_markdown"]
    print("\n" + markdown)
    out = Path(args.out or f"samples/{_slug(args.role)}-{_slug(args.location)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False))
    (out / "brief.md").write_text(markdown)
    (out / "questions.json").write_text(
        json.dumps(
            {"pauses": asked, "answers": brief["run_notes"]["questions_and_answers"]},
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"Saved to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
