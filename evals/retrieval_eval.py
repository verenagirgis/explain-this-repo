"""Compare retrieval setups on labeled questions. No API key needed.

python evals/retrieval_eval.py                  # the main comparison
python evals/retrieval_eval.py --repos flask    # one repo
python evals/retrieval_eval.py --slow           # also test the transformer embedding model
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from common import RESULTS, load_sets, overlaps, eval_index  # isort: skip

from explain_this_repo.embed import load_embedder
from explain_this_repo.retrieval import Retriever

POTION = "minishlab/potion-retrieval-32M"
BGE = "BAAI/bge-small-en-v1.5"

SETUPS = [  # label, chunking, embedding model, strategy
    ("BM25, line windows (baseline)", "lines", POTION, "keyword"),
    ("BM25, code-aware chunks", "code", POTION, "keyword"),
    ("Vector, static model", "code", POTION, "vector"),
    ("BM25 + structure, line windows", "lines", POTION, "keyword+structure"),
    ("BM25 + structure", "code", POTION, "keyword+structure"),
    ("Hybrid + structure, static model", "code", POTION, "hybrid+structure"),
]
TRANSFORMER = [  # building these indexes takes a few minutes the first time
    ("Vector, bge-small", "code", BGE, "vector"),
    ("Hybrid (RRF), bge-small", "code", BGE, "hybrid"),
    ("Hybrid + structure, bge-small, line windows", "lines", BGE, "hybrid+structure"),
    ("**Hybrid + structure, bge-small (default)**", "code", BGE, "hybrid+structure"),
    ("Hybrid + structure + re-rank, bge-small", "code", BGE, "hybrid+structure+rerank"),
]


def score(question, hits) -> dict:
    found = [next((i for i, h in enumerate(hits, 1) if overlaps(g, h.path, h.start_line, h.end_line)), 0)
             for g in question.gold]  # fmt: skip
    first = min((r for r in found if r), default=0)
    paths = {h.path for h in hits[:5]}
    return {
        "recall@5": mean(1.0 if 0 < r <= 5 else 0.0 for r in found),
        "recall@10": mean(1.0 if 0 < r <= 10 else 0.0 for r in found),
        "file_recall@5": mean(1.0 if g.path in paths else 0.0 for g in question.gold),
        "mrr@10": 1 / first if first else 0.0,
    }


def run(setup, sets, split: str | None = None) -> tuple[dict, list[dict]]:
    label, chunking, model, strategy = setup
    rows = []
    for repo in sets:
        store = eval_index(repo, chunking=chunking, embedding_model=model)
        retriever = Retriever(store, load_embedder(model), strategy)
        retriever.search("warm up", 10)  # model loading is not query latency
        for q in repo.questions:
            if not q.gold or (split and q.split != split):
                continue
            start = time.perf_counter()
            hits = [h.chunk for h in retriever.search(q.question, 10)]
            ms = (time.perf_counter() - start) * 1000
            rows.append({"id": q.id, "repo": repo.key, "split": q.split, "ms": ms, **score(q, hits)})
    metrics = ("recall@5", "recall@10", "file_recall@5", "mrr@10")
    summary = {"setup": label, "chunking": chunking, "embedding": model, "strategy": strategy}
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"]].append(r)
        groups[f"{r['split']}/{r['repo']}"].append(r)
        groups["all"].append(r)
    for name, members in sorted(groups.items()):
        summary[name] = {m: round(mean(r[m] for r in members), 3) for m in metrics} | {"n": len(members)}
    summary["median_ms"] = round(sorted(r["ms"] for r in rows)[len(rows) // 2], 1)
    return summary, rows


def table(summaries: list[dict], repos: list[str]) -> str:
    head = ["Setup", "Dev R@5", "Test R@5", *(f"{r} test" for r in repos), "Test R@10", "Test file R@5",
            "Test MRR", "ms"]  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for s in summaries:
        t = s["test"]
        cells = [s["setup"], s["dev"]["recall@5"], t["recall@5"], *(s[f"test/{r}"]["recall@5"] for r in repos),
                 t["recall@10"], t["file_recall@5"], t["mrr@10"]]  # fmt: skip
        body = [c if isinstance(c, str) else f"{c:.2f}" for c in cells]
        lines.append("| " + " | ".join([*body, f"{s['median_ms']:.0f}"]) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", nargs="*")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--dev-only", action="store_true", help="print dev misses; use this while tuning")
    args = parser.parse_args()
    sets = load_sets(args.repos)
    summaries, details = [], {}
    if args.dev_only:
        chosen = [s for s in SETUPS + TRANSFORMER if "rerank" not in s[3]]
    else:
        chosen = SETUPS + ([] if args.fast else TRANSFORMER)
    # Build each index once before the setups run side by side.
    for chunking, model in dict.fromkeys((c, m) for _, c, m, _ in chosen):
        for repo in sets:
            eval_index(repo, chunking=chunking, embedding_model=model).close()
    split = "dev" if args.dev_only else None
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, chosen, [sets] * len(chosen), [split] * len(chosen)))
    for summary, rows in results:
        summaries.append(summary)
        details[summary["setup"]] = rows
        if args.dev_only:
            misses = [r["id"] for r in rows if r["split"] == "dev" and r["recall@5"] < 1]
            print(f"{summary['dev']['recall@5']:.3f} {summary['dev']['mrr@10']:.3f} {summary['setup']}: {misses}")
    if args.dev_only:
        return
    text = table(summaries, [s.key for s in sets])
    print(text)
    if not args.repos and not args.fast:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "retrieval.json").write_text(json.dumps({"summary": summaries, "rows": details}, indent=1) + "\n")
        (RESULTS / "retrieval.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
