"""Build the knowledge graph in Neo4j from the downloaded Flink tickets.

Level 1 (intra-ticket tree): each ticket gets section nodes (summary, description,
code blocks, comments) and links to shared category nodes (priority, component, ...).
Level 2 (inter-ticket graph): explicit Jira links become typed edges between tickets.

Rebuilds the whole graph from scratch on every run.
"""

from collections import defaultdict
from datetime import datetime
from pathlib import Path
import os
import re

from dotenv import load_dotenv
from neo4j import GraphDatabase

from inspect_data import load_tickets


PROJECT_DIR = Path(__file__).resolve().parent.parent
NEO4J_URI = "neo4j://localhost:7687"
NEO4J_USER = "neo4j"
BATCH_SIZE = 500

# Jira link type name -> our edge type. Edges point in Jira's "outward" direction.
# Types not listed here (or with no direction) become RELATES_TO.
LINK_TYPES = {
    "Duplicate": "DUPLICATES",
    "Problem/Incident": "CAUSES",
    "Reference": "RELATES_TO",
    "Related": "RELATES_TO",
    "Blocker": "BLOCKS",
    "Cloners": "CLONE_OF",
    "Regression": "BREAKS",
    "Completes": "FIXES",
    "dependent": "DEPENDS_ON",
    "Required": "DEPENDS_ON",
    "Supercedes": "SUPERSEDES",
    "Child-Issue": "PARENT_OF",
    "Container": "CONTAINS",
    "Incorporates": "INCORPORATES",
    "Issue split": "SPLIT_TO",
    "Testing": "DISCOVERED",
}

# {code}...{code}, {code:java}...{code}, {noformat}...{noformat}
CODE_BLOCK = re.compile(r"\{(code|noformat)(?::[^}]*)?\}(.*?)\{\1\}", re.DOTALL)

CONSTRAINTS = [
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Ticket) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Summary) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Description) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Environment) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:CodeBlock) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Comment) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Priority) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Component) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Version) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Label) REQUIRE n.name IS UNIQUE",
]

DELETE_ALL = "MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS"

TICKET_QUERY = """
UNWIND $rows AS row
MERGE (t:Ticket {key: row.key})
SET t.resolution = row.resolution,
    t.status = row.status,
    t.created = datetime(row.created),
    t.resolved = datetime(row.resolved)
MERGE (s:Summary {key: row.key})
SET s.value = row.summary
MERGE (t)-[:HAS_SUMMARY]->(s)
FOREACH (_ IN CASE WHEN row.description IS NULL THEN [] ELSE [1] END |
    MERGE (d:Description {key: row.key})
    SET d.value = row.description
    MERGE (t)-[:HAS_DESCRIPTION]->(d)
)
FOREACH (_ IN CASE WHEN row.environment IS NULL THEN [] ELSE [1] END |
    MERGE (e:Environment {key: row.key})
    SET e.value = row.environment
    MERGE (t)-[:HAS_ENVIRONMENT]->(e)
)
FOREACH (block IN row.code_blocks |
    MERGE (c:CodeBlock {id: block.id})
    SET c.key = row.key, c.kind = block.kind, c.value = block.value
    MERGE (t)-[:HAS_CODE]->(c)
)
"""

CATEGORY_QUERY = """
UNWIND $rows AS row
MATCH (t:Ticket {key: row.key})
FOREACH (name IN row.priority |
    MERGE (p:Priority {name: name})
    MERGE (t)-[:HAS_PRIORITY]->(p)
)
FOREACH (name IN row.components |
    MERGE (c:Component {name: name})
    MERGE (t)-[:IN_COMPONENT]->(c)
)
FOREACH (name IN row.affects_versions |
    MERGE (v:Version {name: name})
    MERGE (t)-[:AFFECTS_VERSION]->(v)
)
FOREACH (name IN row.fix_versions |
    MERGE (v:Version {name: name})
    MERGE (t)-[:FIXED_IN_VERSION]->(v)
)
FOREACH (name IN row.labels |
    MERGE (l:Label {name: name})
    MERGE (t)-[:HAS_LABEL]->(l)
)
"""

COMMENT_QUERY = """
UNWIND $rows AS row
MATCH (t:Ticket {key: row.key})
FOREACH (comment IN row.comments |
    MERGE (c:Comment {id: comment.id})
    SET c.key = row.key,
        c.author = comment.author,
        c.created = datetime(comment.created),
        c.value = comment.body
    MERGE (t)-[:HAS_COMMENT]->(c)
)
"""

# The edge type can't be a query parameter in Cypher, so it is filled in from LINK_TYPES.
LINK_QUERY = """
UNWIND $rows AS row
MATCH (a:Ticket {{key: row.source}}), (b:Ticket {{key: row.target}})
MERGE (a)-[r:{edge_type}]->(b)
SET r.jira_type = row.jira_type
"""


def to_iso(jira_date: str | None) -> str | None:
    """Convert Jira's '2026-11-16T11:34:33.000+0000' to ISO '2026-11-16T11:34:33+00:00'."""
    if jira_date is None:
        return None
    return datetime.strptime(jira_date, "%Y-%m-%dT%H:%M:%S.%f%z").isoformat()


def extract_code_blocks(key: str, description: str | None) -> list[dict]:
    if not description:
        return []
    blocks = []
    for i, match in enumerate(CODE_BLOCK.finditer(description)):
        kind, body = match.group(1), match.group(2).strip()
        if body:
            blocks.append({"id": f"{key}#code{i}", "kind": kind, "value": body})
    return blocks


def ticket_row(ticket: dict) -> dict:
    """Flatten one raw Jira ticket into the plain values the Cypher queries need."""
    key = ticket["key"]
    fields = ticket["fields"]
    priority = fields["priority"]
    return {
        "key": key,
        "resolution": fields["resolution"]["name"],
        "status": fields["status"]["name"],
        "created": to_iso(fields["created"]),
        "resolved": to_iso(fields["resolutiondate"]),
        "summary": fields["summary"],
        "description": fields["description"],
        "environment": fields["environment"],
        "code_blocks": extract_code_blocks(key, fields["description"]),
        "priority": [priority["name"]] if priority else [],
        "components": [c["name"] for c in fields["components"]],
        "affects_versions": [v["name"] for v in fields["versions"]],
        "fix_versions": [v["name"] for v in fields["fixVersions"]],
        "labels": fields["labels"],
        "comments": [
            {
                "id": c["id"],
                "author": c["author"]["displayName"],
                "created": to_iso(c["created"]),
                "body": c["body"],
            }
            for c in fields["comment"]["comments"]
        ],
    }


def collect_links(tickets: list[dict]) -> dict[str, list[dict]]:
    """Group explicit links by edge type, keeping only links between tickets we have.

    Every link is stored on both tickets (as outward on one, inward on the other),
    so (source, target, edge_type) is deduplicated with a set.
    """
    known_keys = {t["key"] for t in tickets}
    seen = set()
    links_by_type = defaultdict(list)
    for ticket in tickets:
        for link in ticket["fields"]["issuelinks"]:
            link_type = link["type"]
            if "outwardIssue" in link:
                source, target = ticket["key"], link["outwardIssue"]["key"]
            else:
                source, target = link["inwardIssue"]["key"], ticket["key"]
            if source not in known_keys or target not in known_keys:
                continue
            if link_type["outward"] == link_type["inward"]:
                edge_type = "RELATES_TO"
            else:
                edge_type = LINK_TYPES.get(link_type["name"], "RELATES_TO")
            if (source, target, edge_type) in seen:
                continue
            seen.add((source, target, edge_type))
            links_by_type[edge_type].append(
                {"source": source, "target": target, "jira_type": link_type["name"]}
            )
    return links_by_type


def batches(items: list, size: int = BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def main() -> None:
    load_dotenv(PROJECT_DIR / ".env")
    password = os.environ["NEO4J_PASSWORD"]

    tickets = load_tickets()
    rows = [ticket_row(t) for t in tickets]
    links_by_type = collect_links(tickets)
    print(f"Prepared {len(rows)} tickets")

    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, password)) as driver:
        driver.verify_connectivity()
        print("Connected to Neo4j")

        with driver.session() as session:
            session.run(DELETE_ALL).consume()
        print("Cleared old graph")

        for constraint in CONSTRAINTS:
            driver.execute_query(constraint)

        for query, label in [
            (TICKET_QUERY, "tickets + sections"),
            (CATEGORY_QUERY, "categories"),
            (COMMENT_QUERY, "comments"),
        ]:
            for batch in batches(rows):
                driver.execute_query(query, rows=batch)
            print(f"Loaded {label}")

        for edge_type, links in sorted(links_by_type.items()):
            for batch in batches(links):
                driver.execute_query(LINK_QUERY.format(edge_type=edge_type), rows=batch)
            print(f"  {edge_type}: {len(links)} edges")

    print("Done")


if __name__ == "__main__":
    main()
