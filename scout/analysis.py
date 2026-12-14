import hashlib
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from .config import HIGH_N, MEDIUM_N, SALARY_DISCLOSURE_FLOOR

PERIOD_FACTORS = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}
HOURLY_CEILING = 300

STOPWORDS = {"and", "of", "the", "for", "a", "an", "in", "at", "to", "with"}
LEGAL_SUFFIXES = re.compile(
    r"\b(pvt|private|ltd|limited|inc|incorporated|llc|llp|plc|corp|corporation|co|gmbh)\b\.?",
    re.IGNORECASE,
)

SKILL_ALIASES = {
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "psql": "postgresql",
    "js": "javascript",
    "java script": "javascript",
    "node": "node.js",
    "nodejs": "node.js",
    "node js": "node.js",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "advanced excel": "excel",
    "powerbi": "power bi",
    "microsoft power bi": "power bi",
    "ms power bi": "power bi",
    "k8s": "kubernetes",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "ml": "machine learning",
    "amazon web services": "aws",
    "aws cloud": "aws",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "azure cloud": "azure",
    "microsoft azure": "azure",
    "ms sql": "sql server",
    "mssql": "sql server",
    "microsoft sql server": "sql server",
    "tableau desktop": "tableau",
    "reactjs": "react",
    "react.js": "react",
    "vuejs": "vue.js",
    "vue": "vue.js",
    "golang": "go",
    "c sharp": "c#",
    "dotnet": ".net",
    "dot net": ".net",
    "genai": "generative ai",
    "gen ai": "generative ai",
    "llms": "llm",
    "large language models": "llm",
    "large language model": "llm",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "structured query language": "sql",
    "my sql": "mysql",
    "bom": "bill of materials",
    "bill of materials bom": "bill of materials",
    "py": "python",
    "python3": "python",
    "python programming": "python",
    "sql queries": "sql",
}

SKILL_DISPLAY = {
    "sql": "SQL",
    "aws": "AWS",
    "llm": "LLM",
    "ci/cd": "CI/CD",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "javascript": "JavaScript",
    "node.js": "Node.js",
    "vue.js": "Vue.js",
    "power bi": "Power BI",
    "scikit-learn": "scikit-learn",
    "sql server": "SQL Server",
    "c#": "C#",
    ".net": ".NET",
    "etl": "ETL",
    "api": "API",
    "apis": "APIs",
    "html": "HTML",
    "css": "CSS",
    "nosql": "NoSQL",
    "gcp": "GCP",
    "bi": "BI",
}


ACRONYMS = {
    "cad", "cam", "cnc", "bom", "erp", "crm", "sap", "ai", "ui", "ux", "hvac", "plc",
    "scada", "fea", "cfd", "iot", "gis", "bim", "qa", "seo", "kpi", "sla", "etl", "sql",
}
SMALL_WORDS = {"of", "and", "for", "the", "to", "in", "or"}


def _display_from_key(key: str) -> str:
    out = []
    for i, tok in enumerate(key.split(" ")):
        if tok in ACRONYMS:
            out.append(tok.upper())
        elif tok in SMALL_WORDS and i > 0:
            out.append(tok)
        else:
            out.append(tok[:1].upper() + tok[1:])
    return " ".join(out)


def clean_text(value) -> str:
    text = re.sub(r"<[^>]+>", "", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def normalise_company(name: str) -> str:
    name = LEGAL_SUFFIXES.sub("", clean_text(name).lower())
    return re.sub(r"[^a-z0-9 ]+", "", name).strip()


def posting_key(title: str, company: str, location: str) -> str:
    base = "|".join(
        [
            re.sub(r"[^a-z0-9]+", " ", clean_text(title).lower()).strip(),
            normalise_company(company),
            re.sub(r"[^a-z0-9]+", " ", clean_text(location).lower()).strip(),
        ]
    )
    return hashlib.sha1(base.encode()).hexdigest()[:16]


def _tokens(text: str) -> set[str]:
    out = set()
    for tok in re.findall(r"[a-z0-9+#.]+", text.lower()):
        tok = tok.strip(".")
        if not tok or tok in STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.add(tok)
    return out


def is_title_relevant(title: str, variants: list[str]) -> bool:
    title_tokens = _tokens(clean_text(title))
    for variant in variants:
        needed = _tokens(variant)
        if not needed:
            continue
        required = math.ceil(0.6 * len(needed))
        if len(needed & title_tokens) >= required:
            return True
    return False


def annual_salary(posting: dict) -> tuple[float | None, str | None]:
    if posting.get("salary_is_predicted"):
        return None, "predicted"
    values = [
        float(v)
        for v in (posting.get("salary_min"), posting.get("salary_max"))
        if v not in (None, "", 0) and float(v) > 0
    ]
    if not values:
        return None, None
    value = sum(values) / len(values)
    period = (posting.get("salary_period") or "").lower() or None
    if period in PERIOD_FACTORS:
        return value * PERIOD_FACTORS[period], None
    if value <= HOURLY_CEILING:
        return value * PERIOD_FACTORS["hour"], "assumed_hourly"
    return value, None


def salary_stats(postings: list[dict], currency: str) -> dict:
    values, assumed_hourly = [], 0
    for p in postings:
        value, flag = annual_salary(p)
        if value is None:
            continue
        if flag == "assumed_hourly":
            assumed_hourly += 1
        values.append(value)
    dropped = 0
    if len(values) >= 5:
        mid = statistics.median(values)
        kept = [v for v in values if mid / 10 <= v <= mid * 10]
        dropped = len(values) - len(kept)
        values = kept
    n_total = len(postings)
    stats = {
        "n_disclosed": len(values),
        "share_disclosed": round(len(values) / n_total, 4) if n_total else 0.0,
        "currency": currency,
        "period": "year",
        "median": None,
        "p25": None,
        "p75": None,
        "min": None,
        "max": None,
        "n_outliers_dropped": dropped,
        "n_assumed_hourly": assumed_hourly,
    }
    if not values:
        return stats
    values.sort()
    stats["median"] = round(statistics.median(values))
    stats["min"] = round(values[0])
    stats["max"] = round(values[-1])
    if len(values) >= 4:
        q = statistics.quantiles(values, n=4, method="inclusive")
        stats["p25"], stats["p75"] = round(q[0]), round(q[2])
    return stats


def _alias_key(skill: str) -> str:
    key = re.sub(r"\s+", " ", skill.strip().lower())
    key = re.sub(r"[^\w\s.+#/\-]", "", key).strip()
    return SKILL_ALIASES.get(key, key)


def canonical_skill(skill: str) -> tuple[str, str] | None:
    raw = clean_text(skill)
    if not raw or len(raw) > 40:
        return None
    key = _alias_key(raw)
    if not key:
        return None
    if key in SKILL_DISPLAY:
        return key, SKILL_DISPLAY[key]
    if any(c.isupper() for c in raw[1:]) or raw.isupper():
        display = raw if key == raw.lower() else _display_from_key(key)
    else:
        display = _display_from_key(key) if " " in key or key.isalpha() else key
    return key, display


def skill_counts(items: list[dict]) -> list[dict]:
    counts, display = Counter(), {}
    for item in items:
        seen = set()
        for skill in item.get("skills", []):
            canon = canonical_skill(skill)
            if canon:
                seen.add(canon[0])
                display.setdefault(canon[0], canon[1])
        counts.update(seen)
    total = len(items)
    return [
        {
            "skill": display[k],
            "count": c,
            "share": round(c / total, 4) if total else 0.0,
        }
        for k, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def employer_counts(postings: list[dict]) -> tuple[list[dict], int]:
    counts, display = Counter(), {}
    for p in postings:
        name = clean_text(p.get("company"))
        key = normalise_company(name)
        if not key:
            continue
        counts[key] += 1
        display.setdefault(key, name)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"name": display[k], "count": c} for k, c in ranked], len(counts)


def title_counts(postings: list[dict]) -> list[dict]:
    counts, display = Counter(), {}
    for p in postings:
        title = clean_text(p.get("title"))
        key = title.lower()
        if not key:
            continue
        counts[key] += 1
        display.setdefault(key, title)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"title": display[k], "count": c} for k, c in ranked[:8]]


def _age_days(created: str | None, now: datetime) -> float | None:
    if not created:
        return None
    try:
        when = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((now - when).total_seconds() / 86400, 0.0)


def recency_stats(postings: list[dict], now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.get("created"), now) for p in postings) if a is not None]
    if not ages:
        return {"n_dated": 0, "median_age_days": None, "share_last_14_days": None}
    return {
        "n_dated": len(ages),
        "median_age_days": round(statistics.median(ages), 1),
        "share_last_14_days": round(sum(1 for a in ages if a <= 14) / len(ages), 4),
    }


def build_metrics(
    relevant: list[dict],
    items: list[dict],
    n_fetched: int,
    n_title_relevant: int,
    currency: str,
    now: datetime | None = None,
) -> dict:
    employers, n_employers = employer_counts(relevant)
    skills = skill_counts(items)
    return {
        "n_fetched": n_fetched,
        "n_title_relevant": n_title_relevant,
        "n_relevant": len(relevant),
        "n_employers": n_employers,
        "employers": employers[:5],
        "recency": recency_stats(relevant, now),
        "salary": salary_stats(relevant, currency),
        "skills": skills[:10],
        "titles": title_counts(relevant),
    }


def confidence_for(n: int, share: float | None = None) -> str:
    level = "High" if n >= HIGH_N else "Medium" if n >= MEDIUM_N else "Low"
    if share is not None and share < SALARY_DISCLOSURE_FLOOR and level == "High":
        level = "Medium"
    return level


def money(value, currency: str) -> str:
    return f"{currency} {int(round(value)):,}"


def build_facts(metrics: dict) -> list[dict]:
    n = metrics["n_relevant"]
    facts = []
    rec = metrics["recency"]
    demand = f"{n} relevant postings were found across {metrics['n_employers']} employers"
    if rec["median_age_days"] is not None:
        demand += (
            f"; the median posting is {rec['median_age_days']:g} days old and "
            f"{round(rec['share_last_14_days'] * 100)}% were posted in the last 14 days"
        )
    facts.append(
        {"id": "demand", "kind": "demand", "statement": demand + ".", "n": n,
         "confidence": confidence_for(n)}
    )
    if metrics["employers"]:
        top = ", ".join(f"{e['name']} ({e['count']})" for e in metrics["employers"][:5])
        facts.append(
            {"id": "employers", "kind": "demand",
             "statement": f"Top hiring employers by number of postings: {top}.",
             "n": n, "confidence": confidence_for(n)}
        )
    sal = metrics["salary"]
    if sal["median"] is not None:
        cur = sal["currency"]
        if sal["p25"] is not None:
            body = (
                f"Median annual pay is {money(sal['median'], cur)}; the middle 50% is "
                f"{money(sal['p25'], cur)} to {money(sal['p75'], cur)}"
            )
        else:
            body = (
                f"Median annual pay is {money(sal['median'], cur)} "
                f"(range {money(sal['min'], cur)} to {money(sal['max'], cur)}; too few postings for quartiles)"
            )
        facts.append(
            {"id": "salary", "kind": "compensation",
             "statement": f"{body}, from {sal['n_disclosed']} postings that disclose pay.",
             "n": sal["n_disclosed"],
             "confidence": confidence_for(sal["n_disclosed"], sal["share_disclosed"])}
        )
    else:
        facts.append(
            {"id": "salary", "kind": "compensation",
             "statement": "No relevant postings disclose usable pay, so no salary figure is given.",
             "n": 0, "confidence": "Low"}
        )
    disclosed = sal["n_disclosed"]
    facts.append(
        {"id": "disclosure", "kind": "compensation",
         "statement": f"{round(sal['share_disclosed'] * 100)}% of relevant postings disclose pay "
                      f"({disclosed} of {n}).",
         "n": n, "confidence": confidence_for(n)}
    )
    for i, s in enumerate(metrics["skills"][:5], start=1):
        facts.append(
            {"id": f"skill_{i}", "kind": "skills",
             "statement": f"{s['skill']} is requested in {s['count']} of {n} postings "
                          f"({round(s['share'] * 100)}%).",
             "n": s["count"], "confidence": confidence_for(s["count"])}
        )
    return facts


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    out = set()
    for m in _NUMBER.findall(text or ""):
        out.add(m.replace(",", "").rstrip("."))
    return out


def allowed_numbers(facts: list[dict], metrics: dict) -> set[str]:
    allowed = {str(i) for i in range(0, 11)}
    for f in facts:
        allowed |= numbers_in(f["statement"])
        allowed.add(str(f["n"]))
    for key in ("n_fetched", "n_relevant", "n_employers"):
        allowed.add(str(metrics[key]))
    return allowed


def numbers_ok(text: str, allowed: set[str]) -> bool:
    return numbers_in(text) <= allowed
