"""Sites: the innermost definition that contains a changed line.

A site id is ``path::qualname`` for a function, method or class body, the same
form the call graphs released with the testbed use, and ``path::<module>`` for
module-level code. Lines inside a method belong to the method; lines of a class
body outside its methods belong to the class.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .diffs import AppliedFile, FilePatch, Hunk, apply_patch, parse_unified_diff
from .repo import is_test_path

MODULE = "<module>"


def module_site(path: str) -> str:
    return f"{path}::{MODULE}"


@dataclass(eq=False)
class Definition:
    site: str
    path: str
    qualname: str
    name: str
    kind: str  # "function" or "class"
    start: int  # first line, decorators included
    end: int
    node: ast.AST
    class_site: Optional[str] = None  # enclosing class, for methods
    decorators: List[str] = field(default_factory=list)


class ModuleIndex:
    """Definitions of one module and a line -> site map."""

    def __init__(self, path: str, source: str):
        self.path = path
        self.source = source
        self.lines = source.splitlines()
        self.syntax_error = False
        self.defs: List[Definition] = []
        self.by_qualname: Dict[str, Definition] = {}
        self.import_lines: Set[int] = set()
        try:
            self.tree: Optional[ast.Module] = ast.parse(source)
        except (SyntaxError, ValueError):
            self.tree = None
            self.syntax_error = True
        if self.tree is not None:
            self._collect(self.tree, [], None)
            for node in self.tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    end = getattr(node, "end_lineno", node.lineno) or node.lineno
                    self.import_lines.update(range(node.lineno, end + 1))
        self._line_site = self._build_line_map()

    def _collect(self, node: ast.AST, stack: List[str], class_site: Optional[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = ".".join(stack + [child.name])
                start = min([d.lineno for d in child.decorator_list] + [child.lineno])
                end = getattr(child, "end_lineno", None) or child.lineno
                kind = "class" if isinstance(child, ast.ClassDef) else "function"
                decorators = [_decorator_name(d) for d in child.decorator_list]
                d = Definition(f"{self.path}::{qual}", self.path, qual, child.name, kind,
                               start, end, child, class_site, decorators)
                self.defs.append(d)
                self.by_qualname.setdefault(qual, d)
                inner_class = d.site if kind == "class" else None
                self._collect(child, stack + [child.name], inner_class)
            else:
                self._collect(child, stack, class_site)

    def _build_line_map(self) -> List[str]:
        mapping = [module_site(self.path)] * (len(self.lines) + 2)
        for d in sorted(self.defs, key=lambda x: x.end - x.start, reverse=True):
            for ln in range(d.start, min(d.end, len(self.lines)) + 1):
                mapping[ln] = d.site
        return mapping

    def site_of_line(self, line: int) -> str:
        if 0 < line < len(self._line_site):
            return self._line_site[line]
        return module_site(self.path)

    def site_lines(self) -> Dict[str, List[int]]:
        """Lines owned by each site (its own lines, without nested definitions)."""
        owned: Dict[str, List[int]] = {}
        for ln in range(1, len(self.lines) + 1):
            owned.setdefault(self._line_site[ln], []).append(ln)
        return owned

    def is_module_import_line(self, line: int) -> bool:
        return line in self.import_lines


def _decorator_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


@dataclass
class PatchSites:
    """What a patch touches, with the patched file contents."""

    sites: Set[str]
    patched_files: Dict[str, str]
    applied: List[AppliedFile]
    file_patches: List[FilePatch]
    hunk_sites: Dict[Tuple[int, int], Set[str]]  # (file index, hunk index) -> sites
    edited_paths: Set[str]
    # (file index, hunk index) -> site of each hunk line (None for context and ignored lines)
    line_sites: Dict[Tuple[int, int], List[Optional[str]]] = field(default_factory=dict)


def _line_is_blank(text: str) -> bool:
    return not text.strip()


def sites_touched(base_files: Dict[str, str], patch, exclude_tests: bool = True,
                  ignore_imports: bool = True) -> PatchSites:
    """Sites a patch changes. ``patch`` is diff text or a list of FilePatch.

    Removed lines are mapped in the old file, added lines in the new file.
    Blank lines are ignored; so are module-level import lines when
    ``ignore_imports`` is set, and test files when ``exclude_tests`` is set.
    """
    file_patches = parse_unified_diff(patch) if isinstance(patch, str) else patch
    patched, applied = apply_patch(base_files, file_patches)
    sites: Set[str] = set()
    hunk_sites: Dict[Tuple[int, int], Set[str]] = {}
    line_sites: Dict[Tuple[int, int], List[Optional[str]]] = {}
    edited_paths: Set[str] = set()

    def site_for(index: Optional[ModuleIndex], ln: int) -> Optional[str]:
        if index is None or (exclude_tests and is_test_path(index.path)):
            return None
        text = index.lines[ln - 1] if 0 < ln <= len(index.lines) else ""
        if _line_is_blank(text) or (ignore_imports and index.is_module_import_line(ln)):
            return None
        return index.site_of_line(ln)

    for fi, result in enumerate(applied):
        old_index = ModuleIndex(result.old_path, base_files.get(result.old_path, "")) \
            if result.old_path and result.old_path.endswith(".py") else None
        new_index = ModuleIndex(result.new_path, result.new_text) \
            if result.new_path and result.new_path.endswith(".py") else None
        for hi, hunk in enumerate(file_patches[fi].hunks):
            removed = iter(result.removed[hi])
            added = iter(result.added[hi])
            per_line: List[Optional[str]] = []
            for body in hunk.lines:
                tag = body[:1]
                if tag == "-":
                    per_line.append(site_for(old_index, next(removed)))
                elif tag == "+":
                    per_line.append(site_for(new_index, next(added)))
                else:
                    per_line.append(None)
            touched = {s for s in per_line if s is not None}
            line_sites[(fi, hi)] = per_line
            hunk_sites[(fi, hi)] = touched
            sites |= touched
            edited_paths.update(s.split("::", 1)[0] for s in touched)
    return PatchSites(sites, patched, applied, file_patches, hunk_sites, edited_paths, line_sites)


def drop_site(ps: PatchSites, site: str) -> List[FilePatch]:
    """The patch without the changes that belong to ``site``.

    Removed lines of the site become context again and its added lines are
    dropped, so hunks that also change other sites keep those changes.
    """
    out: List[FilePatch] = []
    for fi, fp in enumerate(ps.file_patches):
        hunks: List[Hunk] = []
        for hi, hunk in enumerate(fp.hunks):
            per_line = ps.line_sites.get((fi, hi), [None] * len(hunk.lines))
            lines: List[str] = []
            for body, owner in zip(hunk.lines, per_line):
                tag = body[:1]
                if owner == site and tag == "-":
                    lines.append(" " + body[1:])
                elif owner == site and tag == "+":
                    continue
                else:
                    lines.append(body)
            if any(ln[:1] in ("-", "+") for ln in lines):
                old_len = sum(1 for ln in lines if ln[:1] in (" ", "-"))
                new_len = sum(1 for ln in lines if ln[:1] in (" ", "+"))
                hunks.append(Hunk(hunk.old_start, old_len, hunk.new_start, new_len, lines))
        if hunks:
            out.append(FilePatch(fp.old_path, fp.new_path, hunks))
    return out


def coverage(reference_sites: Iterable[str], patch_sites: Iterable[str]) -> Tuple[float, bool]:
    """Share of reference sites the patch edits, and whether it edits all of them."""
    ref = set(reference_sites)
    if not ref:
        return 1.0, True
    got = ref & set(patch_sites)
    return len(got) / len(ref), got == ref


def index_files(files: Dict[str, str], exclude_tests: bool = True) -> Dict[str, ModuleIndex]:
    return {
        path: ModuleIndex(path, text)
        for path, text in files.items()
        if path.endswith(".py") and not (exclude_tests and is_test_path(path))
    }
