"""Command line: `explain-repo serve`, `map`, `ask` and `index`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import Step
from .fetch import FetchError
from .llm import LLMError
from .service import Service


def _progress(text: str) -> None:
    print(f"  {text}...", file=sys.stderr)


def _step(step: Step) -> None:
    print(f"  {step.tool}: {step.detail}", file=sys.stderr)


def _print_map(m: dict) -> None:
    if m["purpose"]:
        print(m["purpose"], "\n")
    print("Components")
    for c in m["components"]:
        print(f"  {c['name']} ({c['files']} files): {c['description']}")
    for title, key, label in (("Entry points", "entry_points", "name"), ("Data flow", "data_flow", "step")):
        if m[key]:
            print(f"\n{title}")
            for item in m[key]:
                print(f"  {item[label]} [{item['path']}:{item['start']}-{item['end']}]")
    if m["dependencies"]:
        print("\nDependencies")
        for d in m["dependencies"]:
            print(f"  {d['name']}: {d['used_for']}")
    print(f"\n{m['diagram']}")
    if m["note"]:
        print(f"\n{m['note']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="explain-repo", description="Map a public GitHub repo and ask about it.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="start the web UI")
    serve.add_argument("--port", type=int, default=8321)
    for name, text in (("index", "fetch and index a repo"), ("map", "print the repo map and Mermaid diagram")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("url")
        sub.add_argument("--refresh", action="store_true", help="ignore the cache")
        sub.add_argument("--json", action="store_true")
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("url")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    load_dotenv(Path.cwd() / ".env")  # variables that are already set win

    if args.command == "serve":
        import uvicorn

        from .server import create_app

        print(f"Open http://localhost:{args.port}")
        uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")
        return 0
    try:
        service = Service()
        info = service.index(args.url, _progress, refresh=getattr(args, "refresh", False))
        if args.command == "index":
            print(json.dumps(info, indent=2))
        elif args.command == "map":
            result = service.map(info["id"], refresh=args.refresh)
            print(json.dumps(result, indent=2)) if args.json else _print_map(result)
        else:
            answer = service.ask(info["id"], args.question, on_step=_step)
            if args.json:
                print(json.dumps(answer.to_dict(), indent=2))
            else:
                print(f"\n{answer.text}\n")
                for c in answer.citations:
                    print(f"  {c['path']}:{c['start']}-{c['end']}  {c['url']}")
                if not answer.verified:
                    print("  Some citations failed the check and were removed.")
                print(f"\n  {answer.status}, {answer.turns} turns, {answer.seconds:.0f} s, ${answer.cost_usd:.3f}")
    except (FetchError, LLMError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
