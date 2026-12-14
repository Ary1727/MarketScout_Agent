import os
import time

import requests
from langchain_core.tools import tool

from .analysis import clean_text, posting_key
from .config import SUPPORTED_COUNTRIES

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
PER_PAGE = 50
RETRY_STATUS = {429, 500, 502, 503, 504}


class JobsAPIError(RuntimeError):
    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        session=None,
        sleep=time.sleep,
        max_retries: int = 4,
        timeout: float = 20.0,
    ):
        self.app_id = app_id
        self.app_key = app_key
        self.session = session or requests.Session()
        self._sleep = sleep
        self.max_retries = max_retries
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "AdzunaClient":
        app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
        if not app_id or not app_key:
            raise JobsAPIError(
                "ADZUNA_APP_ID and ADZUNA_APP_KEY are not set. Copy .env.example to .env.",
                fatal=True,
            )
        return cls(app_id, app_key)

    def _redact(self, text: str) -> str:
        for secret in (self.app_id, self.app_key):
            if secret:
                text = text.replace(secret, "***")
        return text

    @staticmethod
    def _delay(attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
        return min(2.0**attempt, 20.0)

    def search(
        self,
        country: str,
        what: str,
        where: str,
        max_days_old: int,
        page: int = 1,
        per_page: int = PER_PAGE,
    ) -> dict:
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "results_per_page": per_page,
            "what": what,
            "max_days_old": max_days_old,
            "sort_by": "date",
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        url = f"{BASE_URL}/{country}/search/{page}"
        attempt = 0
        while True:
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt >= self.max_retries:
                    raise JobsAPIError(self._redact(f"network error: {exc}")[:200])
                self._sleep(self._delay(attempt, None))
                attempt += 1
                continue
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    if attempt >= self.max_retries:
                        raise JobsAPIError("jobs API returned invalid JSON")
                    self._sleep(self._delay(attempt, None))
                    attempt += 1
                    continue
            if resp.status_code in RETRY_STATUS:
                if attempt >= self.max_retries:
                    raise JobsAPIError(
                        f"jobs API still failing with HTTP {resp.status_code} after retries"
                    )
                self._sleep(self._delay(attempt, resp.headers.get("Retry-After")))
                attempt += 1
                continue
            raise JobsAPIError(
                f"jobs API rejected the request with HTTP {resp.status_code}",
                fatal=resp.status_code in (401, 403),
            )


def parse_result(raw: dict, country: str) -> dict:
    title = clean_text(raw.get("title"))
    company = clean_text((raw.get("company") or {}).get("display_name"))
    location = clean_text((raw.get("location") or {}).get("display_name"))
    predicted = str(raw.get("salary_is_predicted", "0")) == "1"
    return {
        "id": str(raw.get("id", "")),
        "key": posting_key(title, company, location),
        "title": title,
        "company": company,
        "location": location,
        "description": clean_text(raw.get("description")),
        "created": raw.get("created"),
        "url": raw.get("redirect_url"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": predicted,
        "salary_period": None,
        "currency": SUPPORTED_COUNTRIES.get(country),
        "country": country,
    }


def make_search_tool(client: AdzunaClient):
    @tool(response_format="content_and_artifact")
    def search_jobs(
        title: str,
        location: str,
        country_code: str,
        max_days_old: int = 30,
        pages: int = 2,
    ) -> tuple[str, list[dict]]:
        """Search real job postings from the Adzuna jobs API.

        Args:
            title: Job title or keywords to search for, for example "Data Analyst".
            location: City, region or state. Use an empty string to search the whole country.
            country_code: Lowercase two letter country code such as "in", "us", "gb".
            max_days_old: Only return postings published within this many days.
            pages: Number of result pages to fetch, 50 postings per page, 1 to 5.
        """
        country = (country_code or "").strip().lower()
        if country not in SUPPORTED_COUNTRIES:
            return (
                f"ERROR: unsupported country_code '{country_code}'. "
                f"Use one of: {', '.join(sorted(SUPPORTED_COUNTRIES))}.",
                [],
            )
        pages = max(1, min(int(pages), 5))
        found, total, error = [], None, None
        for page in range(1, pages + 1):
            try:
                data = client.search(country, title, location, int(max_days_old), page)
            except JobsAPIError as exc:
                error = f"{exc}{' (fatal)' if exc.fatal else ''}"
                break
            total = data.get("count", total)
            results = data.get("results") or []
            found.extend(parse_result(r, country) for r in results)
            if len(results) < PER_PAGE:
                break
        if error and not found:
            return f"ERROR: {error}", []
        summary = (
            f"Fetched {len(found)} postings for '{title}' in '{location or country}' "
            f"({country}); the API reports about {total} matches in total."
        )
        if error:
            summary += f" Stopped early: {error}."
        return summary, found

    return search_jobs
