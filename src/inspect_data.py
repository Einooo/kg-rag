from collections import Counter
from pathlib import Path
import json


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TICKETS_PATH = DATA_DIR / "raw" / "flink_tickets.jsonl"
PAIRS_PATH = DATA_DIR / "eval" / "duplicate_pairs.json"


def load_tickets(path=TICKETS_PATH) -> list[dict]:
    fetched_data = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            ticket = json.loads(line)
            fetched_data.append(ticket)
    return fetched_data


def count_resolutions(tickets: list[dict]) -> Counter:
    names = []
    for ticket in tickets:
        names.append(ticket["fields"]["resolution"]["name"])
    return Counter(names)


def count_links(tickets: list[dict]) -> tuple[int, Counter]:
    with_links = 0
    type_names = []
    for ticket in tickets:
        links = ticket["fields"]["issuelinks"]
        if links:
            with_links += 1
        for link in links:
            type_names.append(link["type"]["name"])
    return with_links, Counter(type_names)


def find_duplicate_pairs(tickets: list[dict]) -> list[tuple[str, str]]:
    fixed_keys = set()
    for ticket in tickets:
        if ticket["fields"]["resolution"]["name"] == "Fixed":
            fixed_keys.add(ticket["key"])

    pairs = []
    for ticket in tickets:
        if ticket["fields"]["resolution"]["name"] != "Duplicate":
            continue
        for link in ticket["fields"]["issuelinks"]:
            if link["type"]["name"] != "Duplicate":
                continue
            other = link.get("outwardIssue") or link.get("inwardIssue")
            if other["key"] in fixed_keys:
                pairs.append((ticket["key"], other["key"]))
                break
    return pairs


def count_truncated_comments(tickets: list[dict]) -> int:
    truncated = 0
    for ticket in tickets:
        comment = ticket["fields"]["comment"]
        if len(comment["comments"]) < comment["total"]:
            truncated += 1
    return truncated


def main() -> None:
    tickets = load_tickets()
    print(f"Loaded {len(tickets)} tickets from {TICKETS_PATH}")

    resolutions = count_resolutions(tickets)
    print("\nTickets by resolution:")
    for name, count in resolutions.most_common():
        print(f"  {name}: {count}")

    with_links, link_types = count_links(tickets)
    print(f"\nTickets with links: {with_links} / {len(tickets)}")
    print("\nLink types:")
    for name, count in link_types.most_common():
        print(f"  {name}: {count}")

    pairs = find_duplicate_pairs(tickets)
    print(f"\nDuplicate tickets: {resolutions['Duplicate']}")
    print(f"Usable test pairs (original is a Fixed ticket in our data): {len(pairs)}")
    PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PAIRS_PATH.open("w", encoding="utf-8") as f:
        json.dump([{"duplicate": d, "original": o} for d, o in pairs], f, indent=2)
    print(f"Saved pairs to {PAIRS_PATH}")

    truncated = count_truncated_comments(tickets)
    print(f"\nTickets with cut-off comments: {truncated} / {len(tickets)}")


if __name__ == "__main__":
    main()
