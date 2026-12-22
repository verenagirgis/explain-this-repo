"""Fetch a public GitHub repo safely.

The repo is hostile until proven otherwise. Nothing from it is executed: no hooks, submodules, LFS
filters, builds or installs. Git runs with an empty config so the user's own settings can't change that.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .config import FetchLimits

_OWNER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
_NAME = re.compile(r"[A-Za-z0-9._-]{1,100}")
_SHA = re.compile(r"[0-9a-f]{40}")

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".idea", ".vscode", ".yarn", ".venv", "venv", "__pycache__",
    "node_modules", "bower_components", "vendor", "third_party", "dist", "site-packages",
}  # fmt: skip
SKIP_NAMES = {
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "bun.lock", "poetry.lock",
    "uv.lock", "Pipfile.lock", "Cargo.lock", "go.sum", "composer.lock", "Gemfile.lock", "deno.lock",
}  # fmt: skip
SKIP_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf", ".zip", ".gz", ".tar", ".jar",
    ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4", ".mov", ".so", ".dll", ".dylib", ".exe", ".bin",
    ".pyc", ".class", ".map", ".snap", ".lock", ".csv", ".parquet", ".ipynb",
}  # fmt: skip


class FetchError(Exception):
    """A problem the user can act on. The message is safe to show."""


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}"


@dataclass(frozen=True)
class SourceFile:
    path: str
    text: str


@dataclass
class Snapshot:
    ref: RepoRef
    commit: str
    files: list[SourceFile]
    skipped: Counter = field(default_factory=Counter)


def parse_repo_url(raw: str) -> RepoRef:
    """Accept `https://github.com/owner/repo` (optionally `.git` or a trailing slash) and nothing else."""
    raw = raw.strip()
    help_text = "Enter a public GitHub repo URL such as https://github.com/pallets/flask"
    if len(raw) > 300 or any(ord(c) < 33 or ord(c) > 126 for c in raw):
        raise FetchError(help_text)
    if raw.startswith("github.com/"):
        raw = "https://" + raw
    try:
        parts = urlsplit(raw)
    except ValueError:
        raise FetchError(help_text) from None
    if parts.scheme != "https" or parts.netloc.lower() not in {"github.com", "www.github.com"}:
        raise FetchError(f"Only https://github.com URLs are supported. {help_text}")
    segments = parts.path.strip("/").split("/")
    if len(segments) != 2 or parts.query or parts.fragment:
        raise FetchError(f"The URL must point to the repo itself. {help_text}")
    owner, name = segments[0], segments[1].removesuffix(".git")
    if not _OWNER.fullmatch(owner) or not _NAME.fullmatch(name) or name in {".", ".."}:
        raise FetchError(help_text)
    return RepoRef(owner, name)


def _git_env(home: str) -> dict[str, str]:
    """A minimal environment: no user config, prompts, credential helpers or inherited secrets."""
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": home,
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "true",
        "GIT_LFS_SKIP_SMUDGE": "1",
        **{k: v for k, v in os.environ.items() if k.lower() in {"https_proxy", "no_proxy", "ssl_cert_file"}},
    }


def _git_args(protocol: str) -> list[str]:
    settings = [
        f"core.hooksPath={os.devnull}",
        "core.symlinks=false",
        "core.fsmonitor=false",
        "credential.helper=",
        "submodule.recurse=false",
        "protocol.allow=never",
        f"protocol.{protocol}.allow=always",
    ]
    return ["git", *(arg for s in settings for arg in ("-c", s))]


def _dir_size(path: Path) -> int:
    total = 0
    for root, _, names in os.walk(path):
        for name in names:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue  # git renames temporary files while we walk
    return total


def _run_git(args: list[str], *, cwd: Path, timeout: float, watch: Path | None = None, max_bytes: int = 0) -> str:
    """Run git in its own process group; kill the group on timeout or when `watch` grows too large."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            args, cwd=cwd, env=_git_env(str(cwd)), stdin=subprocess.DEVNULL, stdout=out, stderr=err,
            start_new_session=True,
        )  # fmt: skip
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    proc.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() > deadline:
                        raise FetchError(f"Fetching took longer than the {timeout:.0f} s limit.") from None
                    if watch and _dir_size(watch) > max_bytes:
                        raise FetchError(
                            f"The repo is larger than the {max_bytes // 1024**2} MB download limit."
                        ) from None
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        out.seek(0)
        err.seek(0)
        if proc.returncode != 0:
            message = err.read(4000).decode("utf-8", "replace").lower()
            if "not found" in message or "could not read username" in message or "authentication" in message:
                raise FetchError("GitHub has no public repo at that URL. It may be private or misspelled.")
            if "could not resolve host" in message or "unable to access" in message:
                raise FetchError("Could not reach GitHub. Check your connection and try again.")
            raise FetchError("Git could not fetch that repo.")
        return out.read(1_000_000).decode("utf-8", "replace")


def resolve_commit(ref: RepoRef, limits: FetchLimits, *, remote: str | None = None) -> str:
    """Ask the remote for its HEAD commit without downloading anything."""
    protocol = "file" if remote else "https"
    with tempfile.TemporaryDirectory() as tmp:
        output = _run_git(
            [*_git_args(protocol), "ls-remote", "--", remote or ref.url, "HEAD"],
            cwd=Path(tmp),
            timeout=limits.resolve_timeout_s,
        )
    commit = output.split("\t", 1)[0].strip()
    if not _SHA.fullmatch(commit):
        raise FetchError("That repo has no commits to read.")
    return commit


@contextmanager
def checkout(ref: RepoRef, commit: str, limits: FetchLimits, *, remote: str | None = None) -> Iterator[Path]:
    """Shallow-fetch exactly one commit into a temporary folder that is deleted afterwards.

    `remote` exists for tests, which fetch from a local fixture repo.
    """
    if not _SHA.fullmatch(commit):
        raise FetchError("A full 40-character commit hash is required.")
    git = _git_args("file" if remote else "https")
    tmp = Path(tempfile.mkdtemp(prefix="explain-repo-"))
    tree = tmp / "tree"
    tree.mkdir()
    started = time.monotonic()
    try:
        steps = [
            ["init", "--quiet", "--template="],
            ["fetch", "--quiet", "--depth=1", "--no-tags", "--no-recurse-submodules", "--",
             remote or ref.url, commit],
            ["checkout", "--quiet", "--detach", "FETCH_HEAD"],
        ]  # fmt: skip
        for step in steps:
            remaining = max(1.0, limits.clone_timeout_s - (time.monotonic() - started))
            _run_git([*git, *step], cwd=tree, timeout=remaining, watch=tree, max_bytes=limits.max_clone_bytes)
        if _dir_size(tree) > limits.max_clone_bytes:
            raise FetchError(f"The repo is larger than the {limits.max_clone_bytes // 1024**2} MB download limit.")
        yield tree
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def split_lines(text: str) -> list[str]:
    """Split on newlines only, so numbers match GitHub and tree-sitter.

    `str.splitlines()` also breaks on form feeds and Unicode separators, which would shift every
    citation after one of them.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _skip_reason(path: Path, size: int, limits: FetchLimits) -> str | None:
    if path.name in SKIP_NAMES:
        return "lockfile"
    if path.suffix.lower() in SKIP_SUFFIXES or path.name.endswith((".min.js", ".min.css")):
        return "asset or data"
    if size > limits.max_file_bytes:
        return "too large"
    return None


def _content_reason(data: bytes) -> str | None:
    if b"\0" in data[:8192]:
        return "binary"
    head = data[:1500].lower()
    if b"do not edit" in head and b"generated" in head or b"@generated" in head:
        return "generated"
    if len(data) > 5000 and len(data) / (data.count(b"\n") + 1) > 300:
        return "minified"
    return None


def read_files(tree: Path, limits: FetchLimits) -> tuple[list[SourceFile], Counter]:
    """Read the text files worth indexing. Everything left out is counted by reason."""
    files: list[SourceFile] = []
    skipped: Counter = Counter()
    total = 0
    for root, dirs, names in os.walk(tree, followlinks=False):
        kept = []
        for d in sorted(dirs):
            if d in SKIP_DIRS or os.path.islink(os.path.join(root, d)):
                if d != ".git":
                    skipped["vendored or tool folder"] += 1
            else:
                kept.append(d)
        dirs[:] = kept
        for name in sorted(names):
            path = Path(root, name)
            if path.is_symlink() or not path.is_file():
                skipped["symlink or special file"] += 1
                continue
            reason = _skip_reason(path, path.stat().st_size, limits)
            data = b"" if reason else path.read_bytes()
            reason = reason or _content_reason(data)
            if reason:
                skipped[reason] += 1
                continue
            text = data.decode("utf-8", "replace").removeprefix("\ufeff").replace("\r\n", "\n")
            if not text.strip():
                skipped["empty"] += 1
                continue
            total += len(data)
            files.append(SourceFile(path.relative_to(tree).as_posix(), text))
            if len(files) > limits.max_files:
                raise FetchError(f"The repo has more than the {limits.max_files:,} file limit.")
            if total > limits.max_total_bytes:
                raise FetchError(f"The repo has more than {limits.max_total_bytes // 1024**2} MB of text.")
    if not files:
        raise FetchError("That repo has no readable source files.")
    return files, skipped


def fetch(ref: RepoRef, commit: str, limits: FetchLimits, *, remote: str | None = None) -> Snapshot:
    with checkout(ref, commit, limits, remote=remote) as tree:
        files, skipped = read_files(tree, limits)
    return Snapshot(ref, commit, files, skipped)
