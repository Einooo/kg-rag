# KG-RAG for Customer-Service QA (reimplementation)

A reimplementation of LinkedIn's paper **"Retrieval-Augmented Generation with Knowledge Graphs for Customer Service Question Answering"** (Xu et al., SIGIR '24, [arXiv:2404.17723](https://arxiv.org/abs/2404.17723)), built on public bug tickets from the Apache Flink Jira instead of LinkedIn's internal support tickets.

The idea of the paper: instead of splitting past tickets into flat text chunks, turn each ticket into a small tree of sections (summary, steps to reproduce, root cause, solution, ...) and connect tickets to each other in a knowledge graph. Retrieval then finds similar past tickets via the graph and their sections, and an LLM answers a new question using them.

**Status: work in progress.** Data collection, the rule-based graph and LLM-based ticket parsing are done or running; embeddings, retrieval and evaluation are next.

## Data

- **10,457 Apache Flink bug tickets** (resolution *Fixed* or *Duplicate*), downloaded from the public Apache Jira REST API with summary, description, comments, components, versions and issue links.
- **519 duplicate-ticket pairs** taken from Jira's *Duplicate* links, used as the evaluation set: given the duplicate, can the system retrieve the original ticket?

The data itself is not in this repository (`data/` is git-ignored); `src/fetch_tickets.py` downloads it again.

## Pipeline

| Step | Script | Status |
|---|---|---|
| 1. Download tickets from Jira | `src/fetch_tickets.py` | done |
| 2. Inspect data, build duplicate-pair eval set | `src/inspect_data.py` | done |
| 3. Rule-based knowledge graph in Neo4j | `src/build_graph.py` | done |
| 4. LLM parsing of tickets into sections | `src/parse_tickets.py` | running |
| 5. Embeddings in Qdrant, `SIMILAR_TO` edges | | next |
| 6. Graph + vector retrieval, answer generation | | planned |
| 7. Evaluation against a flat-chunk RAG baseline | | planned |

### Knowledge graph (step 3)

`build_graph.py` follows the paper's two levels:

- **Intra-ticket tree:** every `Ticket` gets section nodes (`Summary`, `Description`, `Environment`, `CodeBlock`, `Comment`) and links to shared category nodes (`Priority`, `Component`, `Version`, `Label`).
- **Inter-ticket graph:** explicit Jira links become typed edges between tickets (e.g. `DUPLICATES`; link types without a mapping become `RELATES_TO`).

Result: about **96k nodes and 140k relationships**. 81% of tickets have no explicit link to another ticket, which is why step 5 adds embedding-based `SIMILAR_TO` edges.

### LLM parsing (step 4)

`parse_tickets.py` asks a local LLM to split each ticket into `steps_to_reproduce`, `actual_behavior`, `root_cause` and `solution`.

- **Local model instead of an API:** the Groq free tier allowed only ~100 tickets per day, so parsing moved to a local model through Ollama (`gemma4:e4b-it-qat`, about 2 s per ticket on a laptop GPU).
- **Context window:** descriptions, comments and the whole input are cut to fixed lengths so that a ticket fits into the 8k-token context with room for the prompt and the answer. Bot comments and commit notices are filtered out first.
- **Prompt iterations:** the prompt is versioned (`PROMPT_VERSION`, currently 4) and stored with every result. Version 4 dropped `expected_behavior`, because the model kept inventing it by negating the actual behavior.
- **Cleaning model output:** answers like "not specified" or "N/A" are normalised to a real null.
- **Fair sampling and resuming:** tickets are processed in a fixed random order, so a partly parsed dataset is an unbiased sample; results are appended one per line, so a run can be stopped and resumed.
- **Known weakness:** the model sometimes invents a root cause that nobody in the ticket confirmed.

## Setup

Requirements: Python 3.10+, Docker, and [Ollama](https://ollama.com) for step 4.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# .env in the project root
echo NEO4J_PASSWORD=choose-a-password > .env

docker compose up -d            # Neo4j 5.26 and Qdrant 1.13, bound to localhost only

python src/fetch_tickets.py     # download tickets
python src/inspect_data.py      # statistics + data/eval/duplicate_pairs.json
python src/build_graph.py       # build the Neo4j graph

ollama pull gemma4:e4b-it-qat
python src/parse_tickets.py --limit 5 --show   # try a few tickets
python src/parse_tickets.py                    # parse the rest (resumable)
```

## Stack

Python, Neo4j, Qdrant, Docker, Ollama (local LLM), Apache Jira REST API.
