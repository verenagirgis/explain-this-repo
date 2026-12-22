# Explain This Repo

Paste a public GitHub URL. Get a map of the codebase, an architecture diagram, and answers to questions, each linked to the exact lines that support it.

[![CI](https://github.com/verenagirgis/explain-this-repo/actions/workflows/ci.yml/badge.svg)](https://github.com/verenagirgis/explain-this-repo/actions/workflows/ci.yml)

<!-- Demo GIF: record about 20 seconds of loading a repo, asking a question and opening a citation. Save it as
     docs/demo.gif and replace this comment with: ![Demo](docs/demo.gif) -->
*Demo GIF goes here.*

- **Citations are enforced by code.** The agent may only cite lines it opened in this session. A made-up path or line range is rejected before you see it.
- **It says "I couldn't find that"** when the repo doesn't have the answer.
- **Arrows in the diagram come from the import graph,** not from the model.
- **Repo code is never run,** and its text is treated as untrusted.

## Setup

You need Python 3.12 or newer, Git, and an [Anthropic API key](https://platform.claude.com/settings/keys).

```bash
git clone https://github.com/verenagirgis/explain-this-repo && cd explain-this-repo
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # then set ANTHROPIC_API_KEY in .env
explain-repo serve        # open http://localhost:8321
```

Without a key you still get indexing, search and a map built from the folder structure. Questions and the written map need one.

From the command line:

```bash
explain-repo map https://github.com/pallets/flask
explain-repo ask https://github.com/pallets/flask "What happens when a request comes in?"
```

The first load downloads a small embedding model (about 70 MB). Indexes are kept in `~/.cache/explain-this-repo`, one per repo and commit; delete the folder to clear them.

## How it works

1. **Fetch.** A shallow, locked-down `git clone` with limits on time, size and file count.
2. **Index.** Tree-sitter splits code into functions and classes. SQLite holds the text, a keyword index, local embeddings and the import graph.
3. **Answer.** Claude searches, opens files and follows references with read-only tools, within limits of 14 turns, $0.50 and 3 minutes per question. Code checks each citation before the answer is accepted.

More: [technical design](docs/TECHNICAL_DESIGN.md), [decision log](docs/DECISIONS.md), [study guide](docs/STUDY_GUIDE.md).

## Results

### Retrieval

54 labeled questions on pinned commits of flask (Python), gin (Go) and hono (TypeScript). R@5 is the share of labeled locations found in the top 5 results. Settings were chosen on the 18 dev questions; the 36 test questions are for reporting.

| Setup | Dev R@5 | Test R@5 | flask test | gin test | hono test | Test R@10 | Test file R@5 | Test MRR | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25, line windows (baseline) | 0.28 | 0.56 | 0.79 | 0.46 | 0.42 | 0.67 | 0.78 | 0.26 | 1 |
| BM25, code-aware chunks | 0.14 | 0.57 | 0.79 | 0.46 | 0.46 | 0.75 | 0.78 | 0.37 | 1 |
| Vector, static model | 0.06 | 0.28 | 0.54 | 0.21 | 0.08 | 0.40 | 0.56 | 0.17 | 0 |
| BM25 + structure, line windows | 0.36 | 0.74 | 0.83 | 0.62 | 0.75 | 0.89 | 0.89 | 0.50 | 2 |
| BM25 + structure | 0.28 | 0.78 | 1.00 | 0.71 | 0.62 | 0.89 | 0.86 | 0.59 | 1 |
| Hybrid + structure, static model | 0.42 | 0.67 | 0.92 | 0.71 | 0.38 | 0.78 | 0.86 | 0.54 | 2 |
| Vector, bge-small | 0.14 | 0.58 | 0.92 | 0.42 | 0.42 | 0.74 | 0.78 | 0.37 | 11 |
| Hybrid (RRF), bge-small | 0.22 | 0.62 | 0.92 | 0.62 | 0.33 | 0.86 | 0.78 | 0.44 | 16 |
| Hybrid + structure, bge-small, line windows | 0.50 | 0.89 | 1.00 | 1.00 | 0.67 | 0.97 | 0.97 | 0.61 | 11 |
| **Hybrid + structure, bge-small (default)** | 0.53 | 0.83 | 1.00 | 0.92 | 0.58 | 0.89 | 0.89 | 0.66 | 15 |
| Hybrid + structure + re-rank, bge-small | 0.36 | 0.61 | 0.75 | 0.58 | 0.50 | 0.81 | 0.75 | 0.41 | 479 |

What this says: using repo structure helps most, re-ranking hurts, and code-aware chunks only tie with plain line windows. [DECISIONS.md](docs/DECISIONS.md) explains what I did with each result. One test question is worth 2.8 points, so small gaps mean little.

### Answers

All 66 questions: 54 that the repos answer and 12 that they don't.

| Metric | Result |
|---|---:|
| Questions | 66 |
| Citation accuracy: cited lines fully support the claim | 92% (527/575) |
| Partly supported | 8% (48/575) |
| Not supported | 0% (0/575) |
| All citations passed the code check | 100% (54/54) |
| Answer cites a labeled location | 98% (53/54) |
| Correct "I couldn't find that" | 100% (12/12) |
| Wrongly said it couldn't find it | 0% (0/54) |
| Hit a limit or was refused | 0% (0/66) |
| Median time per question | 10 s |
| 90th percentile time | 13 s |
| Mean cost per question | $0.108 |

Answers: claude-opus-5-6. Judge: claude-sonnet-5-6. 2026-12-22. Spent $8.08.

A second model judges support, seeing only each claim and its cited lines. To check that it can say no, I gave it 161 claims with the wrong citation from the same answer: it rejected 151, called 9 partly supported and wrongly accepted 1.

These are well-known repos and one run, so treat the numbers as an upper estimate. In a small test, the agent also ignored four out of four prompt-injection attacks planted in a repo, and reported each one.

### Map

One request per repo and commit, then cached: 12 to 18 s and $0.09 to $0.16 for these repos.

### Indexing

| Repo | Files | Chunks | First load | Again | Cost |
|---|---:|---:|---:|---:|---:|
| pallets/flask | 223 | 1,359 | 29 s | 0.3 s | $0 |
| gin-gonic/gin | 128 | 1,779 | 28 s | 0.3 s | $0 |
| honojs/hono | 540 | 2,843 | 73 s | 0.3 s | $0 |

Measured on an Apple silicon laptop. Nearly all of it is computing embeddings on the CPU.

## Run the evals

```bash
python evals/retrieval_eval.py          # no key; the first run builds indexes, which takes several minutes
python evals/retrieval_eval.py --fast   # skips the setups that need the transformer model
python evals/answer_eval.py --limit 2   # needs a key; a small, cheap check
python evals/answer_eval.py             # all 66 questions, about $8; stops at $15 (change with --budget)
python evals/judge_check.py             # checks the judge with mismatched citations, about $0.30
python evals/redteam.py                 # four prompt-injection attacks, about $0.15
pytest                                  # unit tests: no key, no network
```

Results are written to [`evals/results`](evals/results).

## Limitations

- Public GitHub repos only, at the latest commit of the default branch.
- References are matched by name, not by type. The diagram shows imports, so links through HTTP, queues or dependency injection are missing. Only the strongest links are drawn.
- A valid citation proves the lines exist and were read. It doesn't prove that they support the claim: that is what the answer eval measures.
- A repo can contain comments that are simply false. Open the citation when it matters.
- The eval questions and labels were drafted by Claude from reading the source. The three repos are famous, so the model may know them already; less-known repos could score lower.
- Repos over 6,000 code sections use keyword search only.
- The server is for local use. It has no accounts and listens only on localhost.

## Credits

Built with [Claude Code](https://claude.com/claude-code) and reviewed by me, [@verenagirgis](https://github.com/verenagirgis). MIT license. The page includes [Mermaid](https://github.com/mermaid-js/mermaid) (MIT).
