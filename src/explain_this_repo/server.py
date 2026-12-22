"""Local web UI. Binds to localhost, answers only JSON POSTs from its own page, and has no CORS headers."""

from __future__ import annotations

import json
import logging
import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import answer_model
from .fetch import FetchError
from .llm import LLMError
from .service import Service

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
# Mermaid puts a <style> element in its SVG, hence 'unsafe-inline' for styles. Scripts get no such exception.
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class IndexRequest(BaseModel):
    url: str = Field(max_length=300)


class RepoRequest(BaseModel):
    repo: str = Field(max_length=200)


class Turn(BaseModel):
    question: str = Field(max_length=2_000)
    answer: str = Field(max_length=20_000)


class AskRequest(RepoRequest):
    question: Annotated[str, Field(min_length=1, max_length=2_000)]
    history: list[Turn] = Field(default_factory=list, max_length=20)


class LinesRequest(RepoRequest):
    path: str = Field(max_length=1_000)
    start: int
    end: int


def _stream(work: Callable[[Callable[[dict], None]], dict]) -> StreamingResponse:
    """Run `work` in a thread and send its events, then its result, as one JSON object per line."""
    events: queue.Queue[dict | None] = queue.Queue()

    def run() -> None:
        try:
            events.put({"type": "result", "data": work(events.put)})
        except (FetchError, LLMError) as error:
            events.put({"type": "error", "message": str(error)})
        except Exception:
            log.exception("Request failed")
            events.put({"type": "error", "message": "Something went wrong. The server log has the details."})
        events.put(None)

    def lines() -> Iterator[str]:
        threading.Thread(target=run, daemon=True).start()
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


def create_app(service: Service | None = None) -> FastAPI:
    service = service or Service()
    app = FastAPI(title="Explain This Repo", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        kind = request.headers.get("content-type", "").split(";")[0].strip()
        if request.method == "POST" and kind != "application/json":
            # A cross-site page can't send JSON without a CORS preflight, which this server never approves.
            response = JSONResponse({"detail": "Send application/json."}, status_code=415)
        else:
            response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-cache"
        return response

    # Added last so it runs first. It stops DNS rebinding: a hostile site's name resolving to 127.0.0.1.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])

    @app.exception_handler(FetchError)
    @app.exception_handler(LLMError)
    async def known_error(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config() -> dict:
        return {"can_ask": service.client is not None, "model": answer_model()}

    @app.post("/api/index")
    def index(body: IndexRequest) -> StreamingResponse:
        return _stream(lambda send: service.index(body.url, lambda text: send({"type": "progress", "text": text})))

    @app.post("/api/map")
    def repo_map(body: RepoRequest) -> dict:
        return service.map(body.repo)

    @app.post("/api/ask")
    def ask(body: AskRequest) -> StreamingResponse:
        history = [(t.question, t.answer) for t in body.history]
        return _stream(
            lambda send: service.ask(
                body.repo, body.question, history, lambda step: send({"type": "step", **asdict(step)})
            ).to_dict()
        )

    @app.post("/api/lines")
    def lines(body: LinesRequest) -> dict:
        return service.lines(body.repo, body.path, body.start, body.end)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
