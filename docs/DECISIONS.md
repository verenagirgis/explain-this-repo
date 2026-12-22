# Decision log

One entry per significant decision: context, options, choice, why, tradeoffs, and what would change it. D3, D6 and D7 were left open until there were numbers.

**How to read the retrieval numbers.** They come from `python evals/retrieval_eval.py`: 54 answerable questions on pinned commits of flask, gin and hono. 18 are the dev split, used for tuning. 36 are the test split, used for reporting. One test question is worth 2.8 points, so differences under about 10 points are not conclusive. For close calls the entries also give paired counts: on how many of the 54 questions one setup beat the other. The full table is in [evals/results/retrieval.md](../evals/results/retrieval.md).

## D1. Own the agent loop on the Messages API

- **Context.** The agent needs step and dollar limits, a citation check that can reject an answer, and per-turn cost reporting.
- **Options.** (a) Hand-written loop on the Claude Messages API. (b) The SDK's beta tool runner. (c) Claude Managed Agents, where Anthropic hosts the loop and a sandbox. (d) A framework such as LangChain or LlamaIndex.
- **Choice.** (a).
- **Why.** The loop is where this product's guarantees live: check the budget before each call, record what the model was shown, and turn a failed citation check into a tool error. It is about 150 lines. The tools are local, read-only lookups, so a hosted sandbox would add a beta dependency, session cost and a place to upload the repo without adding capability.
- **Tradeoffs.** We own stop-reason handling, refusals and history rules that a runner would cover.
- **What would change it.** Long-running or multi-hour tasks, code execution, or many concurrent users: then Managed Agents.

## D2. Claude Opus 5.6 as the default model, configurable

- **Context.** The user has an Anthropic key. Answers depend on multi-step code reading.
- **Options.** Opus 5.6 ($4 in / $20 out per million tokens), Sonnet 5.6 ($2 / $10), Haiku 5.5 ($0.10 / $0.50).
- **Choice.** Opus 5.6 at `medium` effort for answers and maps; Sonnet 5.6 as the eval judge. `EXPLAIN_MODEL` overrides it.
- **Why.** Wrong answers are the expensive failure. Prompt caching ($0.20 per million cached tokens) removes most of the input cost of an agent loop. The judge is a different model from the one being graded.
- **Tradeoffs.** Roughly twice the token price of Sonnet. Judge and answerer are from one vendor, so they can share blind spots.
- **Result.** 92% of cited claims fully supported, a median of 10 s and $0.108 per question, in 3 turns. No cheaper model has been measured, so I can't say how much of that quality depends on Opus.
- **What would change it.** The answer eval showing that Sonnet 5.6 or Haiku 5.5 holds citation accuracy. `EXPLAIN_MODEL=claude-sonnet-5-6 python evals/answer_eval.py` tests it.

## D3. Code-aware chunks from tree-sitter

- **Context.** A chunk is the unit of retrieval and usually of citation.
- **Options.** (a) Fixed line windows. (b) Syntax-aware chunks by function, class and type. (c) Whole files.
- **Choice.** (b), with (a) as the fallback for prose, config and unknown languages.
- **What I expected.** Code-aware chunks would clearly beat line windows on recall.
- **What the eval showed.** They didn't. It is a tie:

| Same retrieval, different chunks | Dev R@5 | Test R@5 | Test MRR |
|---|---:|---:|---:|
| Hybrid + structure, line windows | 0.50 | **0.89** | 0.61 |
| Hybrid + structure, code-aware | **0.53** | 0.83 | **0.66** |

  Code-aware chunks win on 4 questions and lose on 6. BM25 alone is also a tie (0.57 and 0.56 on test).
- **Why keep them.** For reasons other than recall. The hit is a whole named function, so citations have clean boundaries. The symbol table that comes from the same parse powers `find_references`, the "names a symbol" ranking signal, the outline in the repo map and the diagram. The first relevant hit also ranks slightly higher (MRR). None of that justifies a claim that they improve recall.
- **A fix the eval forced.** The first version produced many tiny fragments (a lone import, a closing registration line), which crowded the results. Unnamed fragments under 6 lines now join a neighbor.
- **Tradeoffs.** A grammar and node table per language; long functions still need splitting; more code than a window function.
- **What would change it.** A larger question set showing that line windows really are better. A hybrid (search windows, then snap to the enclosing function) would be the next thing to try.

## D4. Official grammar wheels, not a language pack

- **Context.** Parsing 11 languages needs compiled grammars.
- **Options.** (a) The `tree-sitter-<language>` packages. (b) `tree-sitter-language-pack`, 400+ languages.
- **Choice.** (a).
- **Why.** Version 2 of the pack ships a download manager and an on-disk library cache, so native code can arrive at runtime. The individual packages are maintained by the tree-sitter project, bundle the grammar in the wheel, work offline and are pinned like any dependency.
- **Tradeoffs.** Adding a language is a dependency plus a table entry.
- **What would change it.** Demand for dozens of languages.

## D5. SQLite (FTS5) and NumPy, one file per repo and commit

- **Options.** (a) SQLite file per index. (b) Vector database (Qdrant, Chroma, pgvector). (c) JSON or pickle files.
- **Choice.** (a), with vectors as float32 blobs and exact cosine search.
- **Why.** The data is small, write-once and read-only after that. A file per `owner/repo@commit` makes the cache key obvious, invalidation trivial (a new commit is a new file) and deletion a single unlink. FTS5 provides BM25 with column weights. Pickle would execute code on load.
- **Tradeoffs.** No sharing across machines; vector search is linear in chunks.
- **What would change it.** Searching across many repos at once, or millions of chunks.

## D6. Local embeddings with bge-small

- **Context.** Anthropic has no embeddings API; its docs point to third-party providers. The user has only an Anthropic key.
- **Options.** (a) Hosted code embeddings, which need a second account and key. (b) A local ONNX model through `fastembed`: `potion-retrieval-32M` (static, about 11,000 chunks per second) or `bge-small-en-v1.5` (transformer, 30 to 70 per second). (c) No embeddings.
- **Choice.** (b) with bge-small. Repos over 6,000 chunks skip embedding and use keyword search with structure priors.
- **Why local.** No extra key, no per-repo cost, repo text stays on the machine, and evals are reproducible.
- **Why bge-small.** The fast model was not worth having:

| All with structure priors, code-aware chunks | Dev R@5 | Test R@5 |
|---|---:|---:|
| No vectors | 0.28 | 0.78 |
| Static model | 0.42 | 0.67 |
| bge-small | **0.53** | **0.83** |

  bge-small beats "no vectors" on 10 questions and loses on 2. The test-split gain alone (two questions) would not be convincing.
- **Tradeoffs.** Embedding is over 95% of indexing time: 28 s for flask or gin and 73 s for hono on a laptop, up to 2 minutes when it is busy. It is paid once per commit. bge-small is an English text model, not a code model.
- **Considered and rejected.** Not embedding test files, which would cut 36 to 55% of the work. It cost one dev question and changed nothing on test. The saving is real, but it makes the index harder to reason about.
- **What would change it.** Users who mostly open new repos (then: answer from keyword search at once and add vectors in the background), or a hosted code model with a large recall gain.

## D7. Hybrid retrieval with structure priors, no re-ranker

- **Context.** The agent's first search decides how many turns, dollars and seconds a question takes.
- **Options and results.** Code-aware chunks; vectors are bge-small.

| Setup | Dev R@5 | Test R@5 | Test MRR | Median ms |
|---|---:|---:|---:|---:|
| BM25 over line windows (baseline) | 0.28 | 0.56 | 0.26 | 1 |
| BM25 | 0.14 | 0.57 | 0.37 | 1 |
| Vector | 0.14 | 0.58 | 0.37 | 11 |
| Hybrid (reciprocal rank fusion) | 0.22 | 0.62 | 0.44 | 16 |
| BM25 + structure | 0.28 | 0.78 | 0.59 | 1 |
| **Hybrid + structure** | **0.53** | **0.83** | **0.66** | 15 |
| Hybrid + structure + re-rank | 0.36 | 0.61 | 0.41 | 479 |

- **Choice.** Hybrid + structure. Against the baseline it is better on 18 questions and worse on 2.
- **What "structure" means.** Two signals from the repo itself. A file's role (source, config, docs, example, test) scales its score, unless the question asks about that role. And if the question names an identifier, the chunk that defines it is added as a third ranking.
- **Why it works.** Tests and docs repeat the vocabulary of a feature more often than its implementation does, so plain similarity prefers them. Adding structure to the hybrid is better on 15 questions and worse on none, a bigger effect than adding vectors.
- **Why fusion by rank.** BM25 and cosine scores have different scales. Reciprocal rank fusion ignores scores, so there is nothing to calibrate.
- **Why no re-ranker.** The cross-encoder (`ms-marco-MiniLM-L-6-v2`) made results worse on 14 questions and better on 2, at 30 times the latency. It is trained on web passages and discards the structure signal. The agent itself is a far better re-ranker: it reads 8 results and searches again.
- **Tuning.** On dev only. The one change that mattered was candidate depth: 200 per ranker, not 50, because a source chunk that is crowded out of the pool by tests can't be promoted. A file-level signal and other field weights moved results by one question or less, so I left them out.
- **Tradeoffs.** The role weights are hand-set. A repo with unusual folders (production code under `examples/`) is ranked wrongly. hono is the weak spot at 0.58: many adapters contain near-identical code.
- **What would change it.** A code-trained re-ranker, or enough real questions to learn the weights.

## D8. Citations are enforced by code

- **Context.** Models can produce plausible paths and line numbers, and the eval repos are famous enough to be in training data.
- **Options.** (a) Ask for citations in the prompt. (b) Claude's native citations feature on documents. (c) An evidence ledger with a validator that can reject the answer.
- **Choice.** (c).
- **Why.** Native citations point into documents or search results supplied to the API, by character or block, and need mapping back to file lines. The ledger works directly in file lines and enforces a stronger rule: you may only cite lines you were shown in this session. Returning failures as a tool error lets the model repair its answer.
- **Tradeoffs.** It proves a citation is real and was read, not that it supports the claim. That is measured separately by a judge.
- **What would change it.** Native citations gaining file-and-line locations.

## D9. The LLM names components, code draws the arrows

- **Options.** (a) Ask the LLM for Mermaid. (b) LLM returns components as JSON, code computes edges from the import and reference graph and emits Mermaid. (c) Fully deterministic diagram.
- **Choice.** (b), with (c) as the fallback without a key.
- **Why.** Grouping and naming need judgment; dependencies are facts. (a) fails on syntax, invents edges and passes injected markup through.
- **Tradeoffs.** Runtime coupling that isn't visible in imports or names (HTTP, queues, dependency injection) is missing from the diagram.
- **What would change it.** Supporting multi-service repos, where those edges matter most.

## D10. Never execute, and assume the repo is hostile

- **Choice.** No build, install or import. Hardened Git. Tools read the index, not the disk. Untrusted text is JSON inside tool results. All tools are read-only and local.
- **Why.** Prompt injection can't be fully prevented by prompting, so the design limits what a successful one could do: there is no tool that writes, executes or sends data anywhere.
- **Tradeoffs.** No dynamic facts: test results, resolved dependency versions or runtime routes.
- **What would change it.** A need for dynamic analysis, which would then run in a disposable sandbox without network or secrets.

## D11. FastAPI with a dependency-free front end

- **Options.** (a) React/Next.js. (b) Streamlit or Gradio. (c) FastAPI and one static page.
- **Choice.** (c), plus a CLI.
- **Why.** There is one screen. No build step means a reviewer runs it with one command, and a strict CSP is simple. Streamlit makes the split view with clickable citations awkward.
- **Tradeoffs.** Hand-written DOM code; not a base for a large front end.
- **What would change it.** Multiple views, auth or a team working on the UI.

## D12. Arrows need an import

- **Context.** The first diagram linked files whenever one mentioned a name that only the other defined. On gin it drew `render` depending on `context.go`, which is backwards.
- **Options.** (a) Imports only. (b) Imports plus shared names. (c) Imports, plus shared names only where the language gives no import to look at.
- **Choice.** (c). For Python, JavaScript, TypeScript, Go, Java and Rust, an arrow needs a resolved import. Shared names count only between files of one Go or Java package, and for languages whose imports aren't resolved (C, C++, C#, PHP, Ruby).
- **Why.** A missing arrow is a gap. A wrong arrow is misinformation, in the part of the product that looks most authoritative. The UI also lists an example file pair for each arrow.
- **Tradeoffs.** Go imports name a package, not a file, so an import links to every file in that package.
- **Two later fixes.** Live maps of hono showed no arrow from its adapters to its core, because they import it by package name (`from 'hono'`). Package names are now resolved inside monorepos. And 24 arrows between 8 boxes was unreadable, so only the strongest are drawn (about 1.5 per component) and the page says how many were left out.
- **What would change it.** Type-aware analysis (SCIP or LSP indexes).

## D13. How answers are evaluated

- **Context.** "Did it answer well?" mixes several questions that fail for different reasons.
- **Choice.** Four separate measures. (1) Validity: does the citation exist, and was it read? Checked by code. (2) Support: do the cited lines prove the claim? Judged by Sonnet 5.6, which sees only the claim and those lines, not the question or the rest of the answer. (3) Agreement with hand-labeled locations. (4) Behavior on 12 questions the repo cannot answer, together with wrongful "couldn't find" on the other 54, because either number alone is easy to game.
- **Why a judge.** Support needs reading. Hiding everything but the evidence stops the judge from using what it knows about these famous repos.
- **Results.** Of 575 cited claims, 92% are fully supported, 8% partly and none unsupported. 53 of 54 answers cite a labeled location. All 12 unanswerable questions got "I couldn't find that", and no answerable one did. In 4 of 66 answers the validator sent a citation back, and the model fixed all of them.
- **Checking the judge.** Zero "unsupported" made me suspicious, so `judge_check.py` gives claims the wrong citation from the same answer. The judge rejected 151 of 161, called 9 partial and accepted 1. It does say no.
- **What the 8% looks like.** In the ones I read, the claim was reasonable but the citation was too narrow: the proof was a line or two outside it, or in a function it calls.
- **Tradeoffs.** The judge can be wrong, and it is from the same vendor as the answerer. Labels were drafted by Claude from reading the source at the pinned commits, and nobody else has reviewed them yet. Labels name one good location; another can be equally right, so (3) understates quality.
- **What would change it.** A human-graded sample, to measure how often the judge agrees with a person. That is the first thing to add.
