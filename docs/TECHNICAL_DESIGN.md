# Technical design: Explain This Repo

Status: written before implementation, then updated to match what was built. Reasons for each choice, with alternatives and numbers, are in [DECISIONS.md](DECISIONS.md) (D1, D2, ...).

## 1. Problem and goals

An engineer dropped into an unfamiliar codebase needs two things: a map, and answers they can check. A fluent answer that cites the wrong file is worse than no answer, because it costs trust and time.

**Goals**

1. Given a public GitHub URL, produce a repo map (purpose, components, entry points, data flow, dependencies) and an architecture diagram.
2. Answer questions with citations to exact files and line ranges that the reader can click.
3. Say "I couldn't find that" when the repo does not contain the answer.
4. Never execute repo code, and treat everything in the repo as untrusted.
5. Bound time, size, steps and dollars, and report them.
6. Measure quality with an eval that a skeptical reader can rerun.

**Non-goals**

- Private repos, other Git hosts, issues, PRs or history.
- Modifying code or opening PRs.
- Precise, compiler-grade references. Reference search is lexical and says so.
- Multi-tenant hosting. The server binds to localhost and has no user accounts.

## 2. Architecture

```mermaid
flowchart LR
  user([User]) --> ui[Web UI / CLI]
  ui --> svc[Service layer]
  subgraph offline [Indexing: no LLM, no code execution]
    fetch[Fetcher<br/>URL allowlist, shallow clone, limits]
    chunk[Chunker<br/>tree-sitter, line-window fallback]
    graph_[Graph builder<br/>imports, symbol references]
    emb[Local embedder<br/>ONNX on CPU]
    fetch --> chunk --> graph_
    chunk --> emb
  end
  svc --> fetch
  graph_ --> db[(SQLite per repo + commit<br/>files, chunks, FTS5, edges, vectors)]
  emb --> db
  subgraph online [Answering]
    agent[Agent loop<br/>step, token and dollar limits]
    tools[Read-only tools<br/>search, open, list, references]
    ledger[Evidence ledger and<br/>citation validator]
    agent --> tools --> ledger
    ledger -- rejects bad citations --> agent
  end
  svc --> agent
  svc --> map[Repo mapper]
  tools --> db
  map --> db
  agent <--> claude[Claude API]
  map <--> claude
```

| Module | Responsibility |
|---|---|
| `fetch.py` | Validate URL, resolve commit, hardened shallow clone, select files |
| `languages.py` | Grammar registry, which syntax nodes are definitions, import extraction |
| `chunker.py` | Source file to chunks and symbols, with exact line ranges |
| `graph.py` | Resolve imports to files; cross-file symbol reference edges |
| `store.py` | One SQLite file per repo and commit; schema and queries |
| `embed.py` | Local embedding model behind a small interface |
| `indexer.py` | Orchestrates the above, records timing |
| `retrieval.py` | Keyword, vector, hybrid, re-rank and structure strategies |
| `tools.py` | The agent's four read-only tools and the evidence ledger |
| `citations.py` | Parse and validate `[path:start-end]` citations |
| `agent.py` | Tool loop, limits, cost accounting |
| `llm.py` | The one place that calls Claude: settings, refusal fallback, cost, errors |
| `repomap.py` | Structured map from the LLM, diagram compiled from the real graph |
| `service.py` | Open, map and ask; shared by both interfaces |
| `server.py`, `cli.py` | Interfaces |

## 3. Indexing pipeline

1. **Validate.** Only `https://github.com/<owner>/<repo>` with strict character sets. No other host, scheme, port, credentials or path. This blocks `file://`, `ext::` and SSRF.
2. **Resolve.** `git ls-remote` gives the HEAD commit. If `<owner>/<repo>@<commit>` is indexed with the current schema version, stop: cache hit.
3. **Clone.** `--depth 1 --single-branch --no-tags --no-recurse-submodules`, hooks disabled, symlinks written as plain files, no credential prompts, no user or system Git config, a wall-clock timeout and a disk-size watchdog.
4. **Select files.** Walk without following symlinks. Skip binaries, vendored and generated code, lockfiles, minified files and files over the size limit. Skips are counted and shown, never silent.
5. **Chunk.** See below.
6. **Graph.** Extract imports with tree-sitter and resolve them to repo files. Add reference edges where a uniquely named symbol is used in another file.
7. **Embed.** Each chunk is embedded with a header (`path`, enclosing scope, name) using a local model. This is the slow step, so it reports progress. Repos over 6,000 chunks skip it and use keyword search with structure priors.
8. **Commit atomically.** Build in a temporary file, then rename. A crash never leaves a half-built index that looks valid.

### Chunking

Tree-sitter finds functions, methods, classes and types. Rules:

- A definition that fits in the size budget is one chunk, including its leading comments and decorators.
- A class that is too large becomes a header chunk plus one chunk per method, each carrying its scope name (`Flask.dispatch_request`).
- A function that is too large is split at line boundaries, and every part keeps the function's name.
- Leftover top-level code (imports, constants, registrations) is grouped into module chunks, so every line of a file is in some chunk.
- Files without a grammar (Markdown, YAML, unknown languages) and files the parser cannot handle use overlapping line windows.

Every chunk stores its 1-based inclusive `start_line` and `end_line` in the original file. Citations depend on this, so coverage and exactness are property-tested.

## 4. Retrieval

Strategies share one interface and are compared in the eval:

| Strategy | What it does |
|---|---|
| `keyword` | BM25 (SQLite FTS5) over code-aware chunks, with identifiers split (`dispatchRequest` to `dispatch request`) |
| `vector` | Cosine similarity over local embeddings, exact search |
| `hybrid` | Reciprocal rank fusion of keyword and vector |
| `hybrid+structure` (**default**) | Hybrid, plus file-role weights and definitions of symbols the question names |
| `...+rerank` | A local cross-encoder over the top 25 candidates |

Each strategy can run over code-aware chunks or fixed line windows. The default reaches Recall@5 of 0.83 on the test questions; the baseline (BM25 over line windows) reaches 0.56. D3, D6 and D7 have the comparison.

Vector search is brute force. The largest allowed repo has tens of thousands of chunks, where one matrix multiply takes milliseconds, so an ANN index would add a dependency and approximate results for no visible gain.

The agent can also search again, follow references and read files, so retrieval has to put the agent near the answer rather than be perfect on the first try.

## 5. Agent loop and tools

A hand-written loop over the Claude Messages API.

| Tool | Returns | Bounds |
|---|---|---|
| `search_code(query, path_prefix?)` | Top chunks with path, lines, symbol, numbered code | 8 results, clipped |
| `open_file(path, start_line?, end_line?)` | Numbered lines | 250 lines per call |
| `list_directory(path?)` | Entries with sizes, languages and main symbols | 200 entries |
| `find_references(symbol)` | Definitions, then lexical uses | 40 hits |
| `submit_answer(status, answer)` | Ends the loop if the citations validate | |

**Evidence ledger.** Tools record every `(path, line)` they show the model. A citation is valid only if the file exists, the range is in bounds and at most 80 lines long, and the model was actually shown those lines. So a citation remembered from training data, or invented, is rejected mechanically.

**Verification is a tool result.** `submit_answer` returns an error listing the bad citations and the model tries again. After two rejections, a third submission is accepted with its invalid citations removed and the answer is marked unverified in the UI. The ledger proves that a citation is real and was read. It does not prove that it supports the claim, which is what the citation-accuracy eval measures.

**Limits** (per question, configurable): 14 model turns, $0.50, 180 seconds. When one is close, the loop asks for a final answer from the evidence so far. If the model still doesn't submit, the result is an explicit `limit_reached`, not a guess. Limits are checked before each call, so spending can pass the limit by at most one call.

**`not_found` has a price too.** It is rejected until the model has searched at least twice, so giving up is never the easy way out.

**Follow-ups.** The last three questions and answers are sent as plain conversation. The ledger starts empty for each question, so old citations must be read again.

**Caching.** The conversation is append-only, so prompt caching makes every turn after the first mostly cache reads.

## 6. Prompts

The system prompt is static and holds: the role, the untrusted-content policy, the citation format, the rule for `not_found`, and advice on using the tools. Repo content never enters the system prompt or a plain user message. It arrives only as JSON inside tool results.

The repo map is a separate request. Its evidence pack (file tree, manifests, README, import graph summary, entry-point candidates) is also delivered as a tool result, and the output is constrained to a JSON schema.

## 7. Repo map and diagram

The LLM groups files into components and explains them. **Code draws the arrows.** Each component names path prefixes, which are checked against the file list. Edges between components are then computed from the import graph (and from shared names only where imports can't tell, see D12), and the Mermaid text is generated by code with escaped labels.

Only the strongest links are drawn, about 1.5 per component, and the page says how many were left out. So the diagram stays readable, always parses, cannot contain injected markup, and does not show a dependency that isn't in the code. Entry points and data-flow steps must point at real lines, and dependencies must appear in a manifest. Anything else is dropped. Without an API key, components fall back to directories and the map still works.

## 8. Failure modes

| Failure | Behavior |
|---|---|
| Bad URL, missing or private repo | Clear error before any clone |
| Repo too large or clone too slow | Process group killed, partial clone deleted, limit named |
| Parser error or unsupported language | Line-window chunks for that file |
| Embedding model can't be downloaded, or repo too large to embed | Index is keyword-only, and says so |
| Citation doesn't validate | Returned to the model twice; then removed, and the answer flagged |
| Step, time or cost limit | Final-answer request, then `limit_reached` |
| Model refusal | Server-side fallback model, then a visible `refused` status |
| API error | SDK retries, then a typed error message with no stack trace |
| Prompt injection in the repo | See below |

## 9. Security

**Assets:** the user's machine, API key and budget, and the correctness of answers. **Attacker:** anyone who can write to a public repo.

| Threat | Mitigation |
|---|---|
| Code execution through clone or indexing | No build, install, import or run. Hooks off, submodules off, LFS filters off, isolated Git config. Tree-sitter only parses. |
| Reading local files through symlinks or `../` | Symlinks are not materialized or followed. Tools read from the index, not the disk, so there is no path to traverse. |
| SSRF or option injection through the URL | Strict allowlist, argument lists without a shell, `--` separator, HTTPS protocol only |
| Resource exhaustion | Limits on time, disk, file count, file size, chunk count; parser timeout |
| Prompt injection in comments and READMEs | Policy in the system prompt; untrusted text only in JSON-encoded tool results; tools are read-only and local, so a hijacked model has nothing to exfiltrate to and nothing to modify; citations are checked by code |
| Markup injection in the UI | Model and repo text is inserted as text nodes only; strict CSP; vendored assets; Mermaid `strict` mode |
| Another website calling the local server | Localhost bind, host allowlist, JSON-only POST, no CORS headers |
| Secret leakage | Key only in the environment; `.env` git-ignored; never logged |

**Residual risk:** a repo can still contain false comments that mislead an answer. The mitigation is that every claim links to the source, so the reader can judge.

## 10. Test and eval plan

**Unit tests** (no network, no key, on every push): URL validation, clone limits against local fixture repos, symlink and hook safety, chunk coverage and line exactness, retrieval behavior, citation parsing and validation, agent loop with a scripted fake model (limits, bad citations, refusal), diagram escaping, server security headers.

**Retrieval eval** (no key): 18 answerable questions per repo on pinned commits of three repos in different languages and sizes. Gold labels are file and line ranges with an anchor string, so label drift is detected automatically. Metric: Recall@5 at chunk level, plus file-level recall and MRR. Questions are split into dev, used for tuning, and test, used for reporting.

**Answer eval** (needs a key): citation validity (mechanical), citation support (LLM judge sees only the claim and the cited lines), agreement with gold locations, correct "couldn't find" rate on questions the repo can't answer, wrongful abstention, latency and cost.

Status: both evals have been run; results are in the [README](../README.md#results). `evals/judge_check.py` tests the judge itself, and `evals/redteam.py` runs four prompt-injection attacks against the live agent. The agent ignored and reported all four, which is encouraging but far too few to call it proven.
