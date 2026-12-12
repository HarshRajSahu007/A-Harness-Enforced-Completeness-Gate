"""Load a repository's Python files from a directory or a snapshot archive."""

from __future__ import annotations

import os
import re
import tarfile
from pathlib import Path
from typing import Dict

_TEST_RE = re.compile(
    r"(^|/)(tests?|testing)/"  # a tests/ or testing/ directory anywhere in the path
    r"|(^|/)test_[^/]*\.py$"  # test_*.py
    r"|_tests?\.py$"  # *_test.py, *_tests.py
    r"|(^|/)conftest\.py$"
)
_SKIP_DIRS = {
    ".git", ".hg", ".svn", ".tox", ".nox", ".venv", "venv", "env", "build", "dist",
    "__pycache__", "node_modules", ".eggs", "site-packages", ".mypy_cache", ".pytest_cache",
}


def is_test_path(path: str) -> bool:
    return bool(_TEST_RE.search(path.replace(os.sep, "/")))


def load_python_files(root: str) -> Dict[str, str]:
    """All .py files under ``root`` as {posix relative path: text}."""
    files: Dict[str, str] = {}
    root_path = Path(root)
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.endswith(".egg-info")]
        for name in filenames:
            if not name.endswith(".py"):
                continue
            full = Path(dirpath) / name
            rel = full.relative_to(root_path).as_posix()
            try:
                files[rel] = full.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return files


def _safe_members(archive: tarfile.TarFile, dest: Path):
    dest = dest.resolve()
    for member in archive.getmembers():
        if member.issym() or member.islnk() or member.isdev():
            continue
        target = (dest / member.name).resolve()
        if dest not in target.parents and target != dest:
            continue  # path traversal attempt: skip
        yield member


def extract_snapshot(archive_path: str, cache_dir: str) -> str:
    """Extract a .tgz snapshot once into ``cache_dir`` and return the repository root.

    If the archive holds a single top-level directory, that directory is the root.
    """
    archive = Path(archive_path)
    name = archive.name
    for suffix in (".tar.gz", ".tgz", ".tar"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    dest = Path(cache_dir) / name
    marker = dest / ".extracted"
    if not marker.exists():
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:*") as tar:
            members = list(_safe_members(tar, dest))
            try:
                tar.extractall(dest, members=members, filter="data")  # Python 3.12+
            except TypeError:
                tar.extractall(dest, members=members)
        marker.write_text("ok")
    entries = [p for p in dest.iterdir() if p.name != ".extracted"]
    if len(entries) == 1 and entries[0].is_dir():
        return str(entries[0])
    return str(dest)
