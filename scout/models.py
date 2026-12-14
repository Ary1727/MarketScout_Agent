from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .config import DEFAULT_TARGET, SUPPORTED_COUNTRIES

Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Confidence = Literal["High", "Medium", "Low"]


class HiringRequest(BaseModel):
    role: str = ""
    location: str = ""
    country_code: str | None = None
    seniority: str | None = None
    work_mode: Literal["remote", "onsite", "hybrid"] | None = None
    currency: str | None = None
    notes: str | None = None

    @field_validator("country_code")
    @classmethod
    def _country(cls, v):
        if not v:
            return None
        v = v.strip().lower()
        return v if v in SUPPORTED_COUNTRIES else None

    @field_validator("role", "location")
    @classmethod
    def _strip(cls, v):
        return (v or "").strip()


class ClarifyDecision(BaseModel):
    is_clear: bool = Field(description="True if the request can be searched as is")
    questions: list[str] = Field(
        default_factory=list, description="1 to 3 short questions when not clear"
    )
    request: HiringRequest = Field(description="Best current parse of the request")
    assumptions: list[str] = Field(
        default_factory=list, description="Assumptions made about vague input"
    )

    @field_validator("questions")
    @classmethod
    def _cap(cls, v):
        return [q.strip() for q in v if q and q.strip()][:3]


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2 to 5 job title variants")
    location: str = Field(description="Place passed to the jobs API, may be empty")
    country_code: str = Field(description="Lowercase two letter country code")
    max_days_old: int = Field(default=30, description="Only postings newer than this")
    target_postings: int = Field(default=DEFAULT_TARGET)
    rationale: str = Field(default="", description="One sentence on the plan")

    @field_validator("title_variants")
    @classmethod
    def _variants(cls, v):
        seen, out = set(), []
        for t in v:
            t = (t or "").strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if not out:
            raise ValueError("at least one title variant is required")
        return out[:6]

    @field_validator("max_days_old")
    @classmethod
    def _days(cls, v):
        return max(1, min(int(v), 180))

    @field_validator("target_postings")
    @classmethod
    def _target(cls, v):
        return max(20, min(int(v), 1000))

    @field_validator("country_code")
    @classmethod
    def _cc(cls, v):
        v = (v or "").strip().lower()
        if v not in SUPPORTED_COUNTRIES:
            raise ValueError(f"unsupported country code {v!r}")
        return v


class PostingAnalysis(BaseModel):
    id: str = Field(description="The posting id exactly as given")
    relevant: bool = Field(description="True if the posting is for the requested role")
    skills: list[str] = Field(
        default_factory=list, description="Up to 12 technical or professional skills"
    )


class BatchAnalysis(BaseModel):
    items: list[PostingAnalysis]


class InsightText(BaseModel):
    fact_id: str
    text: str


class BriefNarrative(BaseModel):
    summary: str = Field(description="2 to 3 sentences on the market")
    insights: list[InsightText] = Field(
        description="One sentence per fact id, wording only, same numbers"
    )
    recommended_title: str
    outlook: Outlook
    outlook_reason: str = Field(description="One line")


class Insight(BaseModel):
    id: str
    text: str
    confidence: Confidence
    n_postings: int


class SalaryBand(BaseModel):
    currency: str
    period: str = "year"
    low: float | None
    median: float
    high: float | None
    n_postings: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand | None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_analysed: int
    search_rounds: int
    assumptions: list[str]
    warnings: list[str]
    events: list[str]


class MarketBrief(BaseModel):
    status: Literal["ok", "insufficient_data"]
    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook | None
    run_notes: RunNotes
