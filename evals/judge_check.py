"""Can the judge say no? Give each claim another claim's citation from the same answer and see if it objects.

python evals/judge_check.py         # needs answers.json from answer_eval.py and an API key; costs about $0.30
"""

from __future__ import annotations

import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from answer_eval import claims, judge  # isort: skip
from common import RESULTS, eval_index, load_sets  # isort: skip

from dotenv import load_dotenv

from explain_this_repo.citations import Citation, parse, remove
from explain_this_repo.embed import DEFAULT_MODEL
from explain_this_repo.llm import make_client

ANSWERS_PER_REPO = 6


def swap(text: str) -> str:
    """Rotate citations between claims, skipping swaps where the two places overlap."""
    items = claims(text)
    out = []
    for i, (claim, own) in enumerate(items):
        other = items[(i + len(items) // 2) % len(items)][1]
        if not any(_overlap(a, b) for a in own for b in other):
            body = remove(claim, set(parse(claim))).replace("\n", " ")
            out.append(f"{body} {' '.join(map(str, other))}")
    return "\n".join(out)


def _overlap(a: Citation, b: Citation) -> bool:
    return a.path == b.path and a.start <= b.end and b.start <= a.end


def main() -> None:
    load_dotenv(Path.cwd() / ".env")
    client = make_client()
    if client is None:
        raise SystemExit("Set ANTHROPIC_API_KEY in .env first.")
    rows = json.loads((RESULTS / "answers.json").read_text())
    rng, jobs = random.Random(0), []  # noqa: S311
    for repo in load_sets():
        store = eval_index(repo, chunking="code", embedding_model=DEFAULT_MODEL)
        mine = [r for r in rows if r and r.get("repo") == repo.key and r["status"] == "answered"]
        jobs += [(store, swap(r["text"])) for r in rng.sample(mine, ANSWERS_PER_REPO)]
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda job: judge(client, *job), jobs))
    counts = Counter(v["verdict"] for verdicts, _ in results for v in verdicts)
    total = sum(counts.values())
    text = (
        f"Judge control: {total} claims paired with the wrong citation from the same answer. "
        f"Unsupported {counts['unsupported']}, partial {counts['partial']}, supported {counts['supported']} "
        f"({100 * counts['supported'] / total:.0f}% wrongly accepted). Cost ${sum(c for _, c in results):.2f}."
    )
    print(text)
    (RESULTS / "judge_check.md").write_text(text + "\n")
    for verdicts, _ in results:
        for v in verdicts:
            if v["verdict"] == "supported":
                print(" accepted:", v["claim"][:220], "|", v["reason"][:140])


if __name__ == "__main__":
    main()
