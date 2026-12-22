# Decision log

One entry per significant decision: context, options, choice, why, tradeoffs, and what would change it. Entries marked **Pending eval** were left open on purpose until there were numbers.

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
- **What would change it.** Eval results showing a cheaper model holds citation accuracy.

## D3. Code-aware chunks from tree-sitter

- **Context.** A chunk is the unit of retrieval and usually of citation.
- **Options.** (a) Fixed line windows. (b) Syntax-aware chunks by function, class and type. (c) Whole files.
- **Choice.** (b), with (a) as the fallback for prose, config and unknown languages.
- **Why.** A window cuts functions in half and mixes unrelated ones, so a hit has ragged boundaries. A syntax chunk is a complete thought with a name, and its name and scope are searchable. The eval includes the `lines` baseline to test this rather than assume it.
- **Tradeoffs.** A grammar and node table per language; long functions still need splitting.
- **What would change it.** The baseline matching it in Recall@5.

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

## D6. Local embeddings

- **Context.** Anthropic has no embeddings API; its docs point to third-party providers. The user has only an Anthropic key.
- **Options.** (a) Hosted code embeddings, which need a second account and key. (b) A local ONNX model through `fastembed`. (c) No embeddings.
- **Choice.** (b). **Pending eval:** which model, and whether vectors earn their place.
- **Why.** No extra key, no per-repo cost, repo text stays on the machine, and evals are reproducible.
- **Tradeoffs.** CPU time during indexing, a one-time model download, and weaker quality than the best hosted models.
- **What would change it.** A hosted model showing a large Recall@5 gain.

## D7. Retrieval strategy

**Pending eval.** Candidates: `lines`, `keyword`, `vector`, `hybrid`, `hybrid+structure`, each with and without re-ranking.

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
