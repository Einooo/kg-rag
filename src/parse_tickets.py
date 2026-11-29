"""Use a local LLM (via Ollama) to split each ticket's text into sections.

For every ticket, the model reads the summary, description and comments and fills
in SECTIONS (steps to reproduce, actual behavior, root cause, solution). Results
are appended to data/parsed/flink_sections_<model>.jsonl, one ticket per line, so
the script can be stopped at any time (Ctrl+C) and resumed by running it again.

Tickets are processed in a fixed random order, so if only part of the dataset gets
parsed, that part is a fair random sample (not biased toward any kind of ticket).

Usage:
    python src/parse_tickets.py --limit 5 --show            # try a few tickets, print results
    python src/parse_tickets.py --model gemma4:12b-it-qat   # use another model
    python src/parse_tickets.py                             # parse everything that is left
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import ollama

from inspect_data import load_tickets


DEFAULT_MODEL = "gemma4:e4b-it-qat"
PROMPT_VERSION = 4  # bump whenever SYSTEM_PROMPT changes, so saved results stay traceable
CONTEXT_TOKENS = 8192
KEEP_ALIVE = "30m"
SEED = 42

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "parsed"

# Input limits in characters. At roughly 3-4 characters per token, the user message
# stays under ~6,000 tokens, leaving room in CONTEXT_TOKENS for the prompt and answer.
MAX_DESCRIPTION_CHARS = 6000
MAX_COMMENT_CHARS = 1500
MAX_INPUT_CHARS = 18000

BOT_AUTHORS = {"ASF GitHub Bot", "Flink Jira Bot"}
COMMIT_HASH = re.compile(r"\b[0-9a-f]{7,40}\b")
COMMIT_WORDS = re.compile(r"(?i)\b(fixed|merge\w*|backport\w*|resolved|committed|pushed)\b")
URL = re.compile(r"https?://[^\s|\]]+")
MIN_COMMENT_WORDS_CHARS = 20  # a comment with less text than this besides links is noise

# Answers a model sometimes writes instead of a real null.
NULL_WORDS = {"null", "none", "n/a", "na", "unknown"}
NOT_STATED = re.compile(
    r"(?i)^not (explicitly |clearly )?(specified|stated|mentioned|provided|given|described)"
)

# expected_behavior was dropped in prompt v4: the model kept inventing it by negating
# actual_behavior, and it added nothing the summary does not already say.
SECTIONS = [
    "steps_to_reproduce",
    "actual_behavior",
    "root_cause",
    "solution",
]

SYSTEM_PROMPT = """You extract structured information from software bug reports \
of the Apache Flink project. The input is one ticket: its summary, description \
and comments. The text may contain Jira markup such as {code}, {noformat}, \
{{inline code}} or *bold*; ignore the markup and read the content.

Fill in these fields:
- steps_to_reproduce: the actions, code or configuration that trigger the bug. \
These must be actions; an error message on its own is not steps.
- actual_behavior: what actually happened, such as an error, exception, wrong \
result or hang. For exceptions, include the exception class and its message, \
not the full stack trace.
- root_cause: why the bug happens, i.e. the underlying problem in the code, \
configuration or design, as explained by someone in the ticket. Symptoms, \
observations, guesses that were not confirmed, or statements that the cause is \
unclear are not a root cause.
- solution: the concrete change that fixed or worked around the bug, such as a \
code change, configuration change, dependency change or revert. Status or \
priority changes, plans ("I will add a test"), and statements like "X is fixing \
this" are not a solution.

Rules:
- Only use information that is written in the ticket. Never guess, infer or \
add your own knowledge.
- If a field is not clearly stated in the ticket, set it to null. An empty or \
missing field is much better than a wrong one.
- Keep the ticket's own wording, including class names, method names, config \
keys and error messages. You may shorten long text, but do not add anything.
- Write at most 3 sentences per field. Never copy logs, dependency trees or \
stack traces; describe the key line instead.
- A comment that only says the fix was merged or committed (for example \
"Fixed in master: a1b2c3d") does not describe a solution. Do not use it as one.
- root_cause explains WHY it broke; solution explains WHAT was changed. Do not \
put the same text in both.

Respond only with JSON containing exactly these fields."""

SCHEMA = {
    "type": "object",
    "properties": {name: {"type": ["string", "null"]} for name in SECTIONS},
    "required": SECTIONS,
}

# Worked examples (few-shot), sent before the real ticket. Small models copy the
# behavior of examples much more reliably than they follow written rules. Both are
# made up; they target the mistakes seen in testing: plans, priority changes and
# reproduction tricks used as a "solution", and root causes that were not stated.
FEW_SHOT = [
    (
        """Summary: Kafka source fails after broker restart

Description:
After restarting one Kafka broker, the job fails with \
"org.apache.kafka.common.errors.TimeoutException: Timeout expired while fetching \
topic metadata". Steps: 1. Start a job reading from Kafka. 2. Restart one broker.

Comments:
The client caches the old broker address and never refreshes the metadata, so \
every fetch goes to the dead broker.
---
Downgraded to Minor since restarting the job recovers it.
---
I will add an ITCase that restarts a broker to catch this in the future.""",
        {
            "steps_to_reproduce": "Start a job reading from Kafka, then restart one Kafka broker.",
            "actual_behavior": "The job fails with org.apache.kafka.common.errors.TimeoutException: "
                               "Timeout expired while fetching topic metadata.",
            "root_cause": "The client caches the old broker address and never refreshes the metadata, "
                          "so every fetch goes to the dead broker.",
            "solution": None,
        },
    ),
    (
        """Summary: File handle leak in CsvReader

Description:
When a CSV file has a malformed line, CsvReader throws and the file stays open. \
I expected the file to be closed even when parsing fails. After a few thousand \
files the TaskManager fails with "Too many open files".

Comments:
I could reproduce it by running the reader on a directory with 5,000 files that \
each contain one malformed line.
---
The reader only closes the stream at the end of a successful parse; the exception \
path skips close().
---
Fixed by moving the close() call into a finally block in CsvReader#readRecords.""",
        {
            "steps_to_reproduce": "Run CsvReader on many files (e.g. 5,000) that each contain a malformed line.",
            "actual_behavior": "CsvReader throws on the malformed line and the file stays open; after a few "
                               "thousand files the TaskManager fails with \"Too many open files\".",
            "root_cause": "The reader only closes the stream at the end of a successful parse; "
                          "the exception path skips close().",
            "solution": "Moved the close() call into a finally block in CsvReader#readRecords.",
        },
    ),
]


def is_noise_comment(comment: dict) -> bool:
    """Bot comments, link-only comments and 'fixed in commit abc123' notices explain nothing."""
    if comment["author"]["displayName"] in BOT_AUTHORS:
        return True
    body = comment["body"]
    if len(URL.sub("", body).strip()) < MIN_COMMENT_WORDS_CHARS:
        return True
    return len(body) < 400 and bool(COMMIT_HASH.search(body)) and bool(COMMIT_WORDS.search(body))


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + " [...]"


def build_user_message(ticket: dict) -> str | None:
    """Turn one ticket into the text the model reads, or None if there is nothing to read."""
    fields = ticket["fields"]
    description = (fields["description"] or "").strip()
    comments = [
        shorten(c["body"].strip(), MAX_COMMENT_CHARS)
        for c in fields["comment"]["comments"]
        if c["body"].strip() and not is_noise_comment(c)
    ]
    if not description and not comments:
        return None

    parts = [f"Summary: {fields['summary']}"]
    if description:
        parts.append("Description:\n" + shorten(description, MAX_DESCRIPTION_CHARS))
    if comments:
        parts.append("Comments:\n" + "\n---\n".join(comments))
    # Long CI/build URLs cost many tokens and tell the model nothing.
    message = URL.sub("<link>", "\n\n".join(parts))
    return shorten(message, MAX_INPUT_CHARS)


def clean_value(value) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or value.lower().rstrip(".") in NULL_WORDS or NOT_STATED.match(value):
        return None
    return value


def build_messages(message: str) -> list[dict]:
    """System prompt, then each worked example as a user/assistant turn, then the real ticket."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_ticket, example_answer in FEW_SHOT:
        messages.append({"role": "user", "content": example_ticket})
        messages.append({"role": "assistant", "content": json.dumps(example_answer)})
    messages.append({"role": "user", "content": message})
    return messages


def output_path(model: str) -> Path:
    """One results file per model, e.g. flink_sections_gemma4_12b-it-qat.jsonl."""
    return OUTPUT_DIR / f"flink_sections_{re.sub(r'[:/]', '_', model)}.jsonl"


def parse_ticket(ticket: dict, model: str) -> dict:
    """Ask the model for the SECTIONS of one ticket and return the record to save."""
    message = build_user_message(ticket)
    if message is None:
        return {
            "key": ticket["key"],
            "sections": dict.fromkeys(SECTIONS),
            "model": None,
            "prompt_version": PROMPT_VERSION,
        }

    response = ollama.chat(
        model=model,
        messages=build_messages(message),
        format=SCHEMA,
        think=False,
        keep_alive=KEEP_ALIVE,
        options={"num_ctx": CONTEXT_TOKENS, "temperature": 0},
    )
    answer = json.loads(response.message.content)
    return {
        "key": ticket["key"],
        "sections": {name: clean_value(answer.get(name)) for name in SECTIONS},
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "input_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
        "seconds": round(response.total_duration / 1_000_000_000, 2),
    }


def load_done_keys(path: Path) -> set[str]:
    """Keys of tickets already saved by earlier runs, so they are skipped."""
    if not path.exists():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["key"])
            except json.JSONDecodeError:
                continue  # a line cut off by a crash; that ticket is simply redone
    return done


def print_record(record: dict, summary: str) -> None:
    print(f"\n=== {record['key']}: {summary}")
    for name in SECTIONS:
        print(f"  {name}: {record['sections'][name]}")
    print()


def print_summary(results: list[dict]) -> None:
    """How often each section was filled in, and the average time per ticket."""
    if not results:
        return
    print(f"\nSummary of this run ({len(results)} tickets):")
    for name in SECTIONS:
        filled = sum(r["sections"][name] is not None for r in results)
        print(f"  {name:20} filled in {filled:4} / {len(results)}")
    timed = [r["seconds"] for r in results if "seconds" in r]
    if timed:
        print(f"  average time per ticket: {sum(timed) / len(timed):.1f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split ticket text into sections with a local LLM.")
    parser.add_argument("--limit", type=int, help="parse at most this many new tickets")
    parser.add_argument("--skip", type=int, default=0,
                        help="skip this many tickets at the start of the shuffled order (for testing on fresh tickets)")
    parser.add_argument("--show", action="store_true", help="print every result in full")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model to use (default {DEFAULT_MODEL})")
    args = parser.parse_args()

    path = output_path(args.model)
    tickets = load_tickets()
    random.Random(SEED).shuffle(tickets)
    tickets = tickets[args.skip:]
    done = load_done_keys(path)
    todo = [t for t in tickets if t["key"] not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"{len(done)} tickets already parsed, {len(todo)} to do now "
          f"(model: {args.model}, prompt v{PROMPT_VERSION}, file: {path.name})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results = []
    try:
        with path.open("a", encoding="utf-8") as out:
            for i, ticket in enumerate(todo, start=1):
                try:
                    record = parse_ticket(ticket, args.model)
                except (ollama.ResponseError, json.JSONDecodeError) as error:
                    print(f"  {ticket['key']}: failed ({error}); it will be retried next run")
                    continue
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                results.append(record)

                if args.show:
                    print_record(record, ticket["fields"]["summary"])
                elapsed = time.time() - started
                eta_hours = elapsed / i * (len(todo) - i) / 3600
                print(f"{i}/{len(todo)}  {ticket['key']}  {record.get('seconds', 0)}s  ETA {eta_hours:.1f}h")
    except KeyboardInterrupt:
        print("\nStopped. Everything parsed so far is saved; run again to continue.")
    print_summary(results)


if __name__ == "__main__":
    main()
