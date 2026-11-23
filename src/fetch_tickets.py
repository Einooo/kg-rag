"""Download Apache Flink bug tickets from the public Jira REST API.

Saves raw tickets, one JSON object per line, to data/raw/flink_tickets.jsonl.
"""

import json
import requests
import time
from pathlib import Path


BASE_URL = "https://issues.apache.org/jira/rest/api/2/search"
JQL = (
    "project = FLINK AND issuetype = Bug "
    "AND resolution in (Fixed, Duplicate) ORDER BY key ASC"
)
FIELDS = [
    "summary", "description", "environment", "priority", "components",
    "versions", "fixVersions", "labels", "status", "resolution",
    "created", "resolutiondate", "issuelinks", "comment",
]
PAGE_SIZE = 100
PAUSE_SECONDS = 1
MAX_RETRIES = 5
HEADERS = {
    "Accept": "application/json",
    "User-Agent": "kg-rag-research (personal learning project)",
}
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "flink_tickets.jsonl"

def fetch_page(start_at: int) -> dict:
    """Fetch one page of search results, retrying on rate limits and server errors."""
    params = {
        "jql": JQL,
        "startAt": start_at,
        "maxResults": PAGE_SIZE,
        "fields": ",".join(FIELDS),
    }
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(BASE_URL, params=params, headers=HEADERS, timeout=30)
        except requests.RequestException as error:
            wait = 5 * 2 ** attempt
            print(f"  network error ({error}), retrying in {wait}s")
            time.sleep(wait)
            continue

        if response.status_code == 429 or response.status_code >= 500:
            wait = 5 * 2 ** attempt
            print(f"  HTTP {response.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue

        response.raise_for_status()
        return response.json()

    raise RuntimeError(f"Giving up on startAt={start_at} after {MAX_RETRIES} attempts")


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    start_at = 0
    total = None

    with OUTPUT_PATH.open("w", encoding="utf-8") as out:
        while total is None or start_at < total:
            page = fetch_page(start_at)
            total = page["total"]
            issues = page["issues"]
            if not issues:
                break

            for issue in issues:
                out.write(json.dumps(issue, ensure_ascii=False) + "\n")

            start_at += len(issues)
            print(f"{start_at} / {total}")
            time.sleep(PAUSE_SECONDS)

    print(f"Saved {start_at} tickets to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()