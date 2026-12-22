from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from explain_this_repo.config import FetchLimits
from explain_this_repo.fetch import RepoRef, Snapshot, SourceFile
from explain_this_repo.indexer import build_index
from explain_this_repo.store import Store
from explain_this_repo.textproc import query_terms

SHOP = {
    "README.md": "# Shop\n\nA small order service.\n",
    "shop/__init__.py": "from .app import create_app\n",
    "shop/app.py": '''"""HTTP entry point."""
from .orders import create_order
from .auth import require_user


def create_app(config):
    """Build the application and register routes."""
    routes = {}
    routes["/orders"] = require_user(create_order)
    return routes
''',
    "shop/auth.py": '''"""Session authentication."""
import hmac


class AuthError(Exception):
    pass


def require_user(handler):
    """Reject requests without a valid session token."""
    def wrapped(request):
        if not hmac.compare_digest(request["token"], "expected"):
            raise AuthError("bad token")
        return handler(request)
    return wrapped
''',
    "shop/orders.py": '''"""Order handling."""


def create_order(request):
    total = sum(item["price"] for item in request["items"])
    return {"total": total}
''',
    "tests/test_auth.py": """from shop.auth import require_user


def test_require_user_rejects_bad_token():
    assert require_user
""",
}


class HashEmbedder:
    """Deterministic bag-of-words vectors: enough to test plumbing without a model download."""

    name = "test-hash"

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(64, dtype=np.float32)
        for term in query_terms(text):
            v[sum(ord(c) * (i + 1) for i, c in enumerate(term)) % 64] += 1
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def documents(self, texts):
        return np.stack([self._one(t) for t in texts])

    def query(self, text):
        return self._one(text)


def make_store(files: dict[str, str], path: Path, embedder=None) -> Store:
    snapshot = Snapshot(RepoRef("acme", "shop"), "a" * 40, [SourceFile(p, t) for p, t in sorted(files.items())])
    build_index(snapshot, path, embedder=embedder, limits=FetchLimits())
    return Store(path)


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def store(tmp_path, embedder):
    s = make_store(SHOP, tmp_path / "shop.sqlite", embedder)
    yield s
    s.close()


@pytest.fixture
def git_repo(tmp_path):
    """Create a local Git repo. Returns a function: files -> (remote URL, commit)."""

    def make(files: dict[str, str | bytes], links: dict[str, str] | None = None) -> tuple[str, str]:
        root = tmp_path / "origin"
        root.mkdir()

        def git(*args: str) -> str:
            identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
            return subprocess.run(
                ["git", *identity, *args], cwd=root, check=True, capture_output=True, text=True
            ).stdout.strip()

        git("init", "-q", "-b", "main")
        for name, content in files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content if isinstance(content, bytes) else content.encode())
        for name, target in (links or {}).items():
            (root / name).symlink_to(target)
        git("add", "-A")
        git("commit", "-q", "-m", "x")
        return root.as_uri(), git("rev-parse", "HEAD")

    return make
