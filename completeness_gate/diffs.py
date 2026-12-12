"""Parse unified diffs and apply them in memory.

Only what the checker needs: file-level patches made of hunks, exact
application with a small offset search (like ``git apply``), and the line
numbers each hunk removes from the old file and adds to the new one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DEV_NULL = "/dev/null"
_MAX_OFFSET = 80  # lines searched on each side when a hunk does not match in place


class PatchError(ValueError):
    """A diff could not be parsed or does not apply to the given files."""


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: List[str] = field(default_factory=list)  # each starts with ' ', '-' or '+'

    def old_block(self) -> List[str]:
        return [ln[1:] for ln in self.lines if ln[:1] in (" ", "-")]


@dataclass
class FilePatch:
    old_path: Optional[str]  # None for a new file
    new_path: Optional[str]  # None for a deleted file
    hunks: List[Hunk] = field(default_factory=list)

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""


@dataclass
class AppliedFile:
    """Result of applying one FilePatch: new text and per-hunk changed lines."""

    path: str
    old_path: Optional[str]
    new_path: Optional[str]
    new_text: str
    removed: List[List[int]]  # per hunk: 1-based line numbers in the old file
    added: List[List[int]]  # per hunk: 1-based line numbers in the new file


def _strip_prefix(path: str) -> Optional[str]:
    path = path.strip().split("\t")[0]
    if path == _DEV_NULL:
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path


def parse_unified_diff(text: str) -> List[FilePatch]:
    """Parse a (git-style or plain) unified diff into file patches."""
    patches: List[FilePatch] = []
    current: Optional[FilePatch] = None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            current = None
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            current = FilePatch(_strip_prefix(line[4:]), _strip_prefix(lines[i + 1][4:]))
            patches.append(current)
            i += 2
            continue
        match = _HUNK_RE.match(line)
        if match:
            if current is None:
                raise PatchError(f"hunk without a file header at diff line {i + 1}")
            old_start = int(match.group(1))
            old_len = int(match.group(2)) if match.group(2) is not None else 1
            new_start = int(match.group(3))
            new_len = int(match.group(4)) if match.group(4) is not None else 1
            hunk = Hunk(old_start, old_len, new_start, new_len)
            seen_old = seen_new = 0
            i += 1
            while i < len(lines) and (seen_old < old_len or seen_new < new_len):
                body = lines[i]
                if body.startswith("\\"):  # "\ No newline at end of file"
                    i += 1
                    continue
                tag = body[:1]
                if body == "":
                    body, tag = " ", " "  # context line whose trailing space was stripped
                if tag == " ":
                    seen_old += 1
                    seen_new += 1
                elif tag == "-":
                    seen_old += 1
                elif tag == "+":
                    seen_new += 1
                else:
                    break
                hunk.lines.append(body)
                i += 1
            while i < len(lines) and lines[i].startswith("\\"):
                i += 1
            current.hunks.append(hunk)
            continue
        i += 1
    return [p for p in patches if p.hunks or p.old_path != p.new_path]


def _same(a: str, b: str) -> bool:
    return a.rstrip("\r\n") == b.rstrip("\r\n")


def _matches_at(old_lines: List[str], block: List[str], start: int) -> bool:
    if start < 0 or start + len(block) > len(old_lines):
        return False
    return all(_same(old_lines[start + j], block[j]) for j in range(len(block)))


def _locate(old_lines: List[str], hunk: Hunk, floor: int) -> int:
    """0-based index where the hunk's old block starts, searching near its stated position."""
    block = hunk.old_block()
    stated = hunk.old_start - 1 if hunk.old_len > 0 else hunk.old_start
    if not block:  # pure insertion: trust the stated position
        return max(stated, floor)
    for offset in range(_MAX_OFFSET + 1):
        for candidate in (stated - offset, stated + offset) if offset else (stated,):
            if candidate >= floor and _matches_at(old_lines, block, candidate):
                return candidate
    raise PatchError(f"hunk @@ -{hunk.old_start},{hunk.old_len} does not match the file")


def apply_file_patch(old_text: str, patch: FilePatch) -> AppliedFile:
    """Apply one file's hunks, in old-file order, to ``old_text``."""
    old_lines = old_text.splitlines() if patch.old_path is not None else []
    out: List[str] = []
    pos = 0
    removed_all: List[List[int]] = []
    added_all: List[List[int]] = []
    order = sorted(range(len(patch.hunks)), key=lambda k: patch.hunks[k].old_start)
    removed_by_hunk: Dict[int, List[int]] = {}
    added_by_hunk: Dict[int, List[int]] = {}
    for k in order:
        hunk = patch.hunks[k]
        start = _locate(old_lines, hunk, pos)
        out.extend(old_lines[pos:start])
        idx = start
        removed: List[int] = []
        added: List[int] = []
        for body in hunk.lines:
            tag, content = body[:1], body[1:]
            if tag == " ":
                out.append(old_lines[idx])
                idx += 1
            elif tag == "-":
                removed.append(idx + 1)
                idx += 1
            else:
                out.append(content)
                added.append(len(out))
        pos = idx
        removed_by_hunk[k] = removed
        added_by_hunk[k] = added
    out.extend(old_lines[pos:])
    for k in range(len(patch.hunks)):
        removed_all.append(removed_by_hunk.get(k, []))
        added_all.append(added_by_hunk.get(k, []))
    new_text = "" if patch.new_path is None else "\n".join(out) + ("\n" if out else "")
    return AppliedFile(patch.path, patch.old_path, patch.new_path, new_text, removed_all, added_all)


def apply_patch(files: Dict[str, str], patches: List[FilePatch]) -> Tuple[Dict[str, str], List[AppliedFile]]:
    """Apply file patches to a {path: text} mapping; returns new mapping and per-file results."""
    new_files = dict(files)
    applied: List[AppliedFile] = []
    for patch in patches:
        if patch.old_path is not None and patch.old_path not in files:
            raise PatchError(f"patch modifies {patch.old_path}, which is not in the repository")
        old_text = files.get(patch.old_path, "") if patch.old_path is not None else ""
        result = apply_file_patch(old_text, patch)
        if patch.old_path is not None and patch.old_path != patch.new_path:
            new_files.pop(patch.old_path, None)
        if patch.new_path is not None:
            new_files[patch.new_path] = result.new_text
        applied.append(result)
    return new_files, applied


def filter_hunks(patches: List[FilePatch], keep) -> List[FilePatch]:
    """Copy of ``patches`` keeping only hunks where ``keep(file_index, hunk_index)`` is true."""
    out: List[FilePatch] = []
    for fi, patch in enumerate(patches):
        hunks = [h for hi, h in enumerate(patch.hunks) if keep(fi, hi)]
        if hunks:
            out.append(FilePatch(patch.old_path, patch.new_path, hunks))
    return out


def count_blocks(patches: List[FilePatch]) -> int:
    """Number of contiguous changed regions across all files (hunks split at context lines)."""
    blocks = 0
    for patch in patches:
        for hunk in patch.hunks:
            in_block = False
            for body in hunk.lines:
                if body[:1] in ("-", "+"):
                    if not in_block:
                        blocks += 1
                        in_block = True
                else:
                    in_block = False
    return blocks
