from .analysis import money
from .models import MarketBrief


def _cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _capitalise(text: str) -> str:
    return " ".join(w[:1].upper() + w[1:] if w.islower() else w for w in text.split())


def to_markdown(brief: MarketBrief) -> str:
    req = brief.request
    place = _capitalise(req.location) or "unknown location"
    role = _capitalise(req.role) or "unknown role"
    lines = [f"# Talent market brief: {role}, {place}", ""]
    if brief.status == "insufficient_data":
        lines += ["> Not enough data to give a market view.", ""]
    lines += ["## Summary", "", brief.summary, ""]
    if brief.hiring_outlook:
        lines += [
            "## Hiring outlook",
            "",
            f"**{brief.hiring_outlook.label}**: {brief.hiring_outlook.reason}",
            "",
        ]
    if brief.insights:
        lines += ["## Insights", "", "| Insight | Confidence | Postings |", "|---|---|---|"]
        for i in brief.insights:
            lines.append(f"| {_cell(i.text)} | {i.confidence} | {i.n_postings} |")
        lines.append("")
    rec = brief.recommendations
    lines += ["## Recommendations", "", f"- **Job title:** {rec.job_title}"]
    if rec.salary_band:
        b = rec.salary_band
        low = money(b.low, b.currency) if b.low is not None else "n/a"
        high = money(b.high, b.currency) if b.high is not None else "n/a"
        lines.append(
            f"- **Salary band (per year):** {low} to {high}, median {money(b.median, b.currency)} "
            f"(from {b.n_postings} postings that disclose pay)"
        )
    else:
        lines.append("- **Salary band:** not enough disclosed pay to suggest one")
    if rec.lead_skills:
        lines.append(f"- **Lead the job description with:** {', '.join(rec.lead_skills)}")
    lines.append("")
    n = brief.run_notes
    lines += ["## Run notes", ""]
    if n.questions_and_answers:
        lines.append("**Questions asked and answers given**")
        for qa in n.questions_and_answers:
            lines.append(f"- Q: {qa['question']} A: {qa['answer'] or '(no answer)'}")
    else:
        lines.append("**Questions asked:** none, the request was clear")
    lines += [
        "",
        f"- Postings fetched (unique): {n.postings_fetched}",
        f"- Postings analysed as relevant: {n.postings_analysed}",
        f"- Search rounds: {n.search_rounds}",
    ]
    if n.assumptions:
        lines += ["", "**Assumptions**"] + [f"- {a}" for a in n.assumptions]
    if n.warnings:
        lines += ["", "**Warnings**"] + [f"- {w}" for w in n.warnings]
    lines.append("")
    return "\n".join(lines)
