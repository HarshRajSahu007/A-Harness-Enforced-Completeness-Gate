"""The checker's three signals and its two hard rules.

Signals score every unedited candidate site:

* graph proximity: 1.0 at one hop from an edited site, 0.5 at two hops;
* name coupling: the candidate uses names the patch removed, renamed or added,
  or calls a function whose signature the patch changed;
* text similarity: TF-IDF cosine between the candidate and the changed lines.

Hard rules flag patches that are incomplete for certain:

* a call site that no longer matches the signature the patch gave a function;
* a removed name that is still referenced.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .graph import RepoModel, caller_units, own_nodes
from .sites import ModuleIndex

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOP = set(keyword.kwlist) | {
    "self", "cls", "none", "true", "false", "args", "kwargs", "return", "isinstance", "len",
    "str", "int", "dict", "list", "set", "tuple", "print", "range", "super", "init", "object",
    "bool", "float", "type", "the", "and", "for", "not", "if", "else",
}
_BUILTINS = set(dir(builtins))


# ---- text similarity -----------------------------------------------------------
def text_tokens(text: str) -> Counter:
    """Identifier tokens: each identifier, lowercased, plus its snake/camel parts."""
    counts: Counter = Counter()
    for ident in _IDENT.findall(text):
        low = ident.lower()
        parts = [p.lower() for chunk in ident.split("_") for p in _PART.findall(chunk)]
        parts = [p for p in parts if len(p) >= 2 and p not in _STOP]
        if len(low) >= 2 and low not in _STOP:
            counts[low] += 1
        if len(parts) > 1:
            counts.update(parts)
    return counts


class TfIdf:
    def __init__(self, docs: Dict[str, Counter]):
        n = len(docs)
        df: Counter = Counter()
        for c in docs.values():
            df.update(c.keys())
        self.default_idf = math.log(n + 1) + 1.0
        self.idf = {t: math.log((n + 1) / (f + 1)) + 1.0 for t, f in df.items()}
        self.postings: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        self.norms: Dict[str, float] = {}
        for site, c in docs.items():
            weights = {t: (1.0 + math.log(v)) * self.idf[t] for t, v in c.items()}
            self.norms[site] = math.sqrt(sum(w * w for w in weights.values()))
            for t, w in weights.items():
                self.postings[t].append((site, w))

    def similarities(self, query: Counter) -> Dict[str, float]:
        q = {t: (1.0 + math.log(v)) * self.idf.get(t, self.default_idf) for t, v in query.items() if v > 0}
        qn = math.sqrt(sum(w * w for w in q.values()))
        if qn == 0:
            return {}
        dots: Dict[str, float] = defaultdict(float)
        for t, qw in q.items():
            for site, w in self.postings.get(t, ()):
                dots[site] += qw * w
        return {s: d / (qn * self.norms[s]) for s, d in dots.items() if self.norms.get(s)}


def site_texts(modules: Dict[str, ModuleIndex]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for index in modules.values():
        for site, lines in index.site_lines().items():
            out[site] = "\n".join(index.lines[ln - 1] for ln in lines)
    return out


# ---- names ---------------------------------------------------------------------
def referenced_names(node: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for sub in own_nodes(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                names.add((alias.asname or alias.name).split(".")[0])
                names.add(alias.name.split(".")[-1])
    return names


def site_references(modules: Dict[str, ModuleIndex]) -> Dict[str, Set[str]]:
    refs: Dict[str, Set[str]] = {}
    for index in modules.values():
        for site, node, _ in caller_units(index):
            refs[site] = referenced_names(node)
    return refs


def _useful_identifier(name: str) -> bool:
    return len(name) >= 3 and name.lower() not in _STOP and name not in _BUILTINS


def diff_identifiers(removed_text: str, added_text: str) -> Tuple[Set[str], Set[str]]:
    """Identifiers only on removed lines, and only on added lines."""
    removed = set(_IDENT.findall(removed_text))
    added = set(_IDENT.findall(added_text))
    return ({n for n in removed - added if _useful_identifier(n)},
            {n for n in added - removed if _useful_identifier(n)})


# ---- signatures ----------------------------------------------------------------
@dataclass(frozen=True)
class Signature:
    positional: Tuple[str, ...]
    posonly: int
    n_defaults: int
    vararg: bool
    kwonly: Tuple[str, ...]
    kwonly_required: Tuple[str, ...]
    kwarg: bool


def signature_of(fn: ast.AST) -> Optional[Signature]:
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    a = fn.args
    posonly = list(getattr(a, "posonlyargs", []))
    positional = tuple(x.arg for x in posonly + list(a.args))
    kwonly = tuple(x.arg for x in a.kwonlyargs)
    required_kw = tuple(x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is None)
    return Signature(positional, len(posonly), len(a.defaults), a.vararg is not None,
                     kwonly, required_kw, a.kwarg is not None)


def call_compatible(call: ast.Call, sig: Signature, drop_first: bool) -> bool:
    """Whether a call can bind to ``sig``; unknowable cases (*args, **kw) count as compatible."""
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return True
    params = list(sig.positional)
    n_defaults = sig.n_defaults
    posonly = sig.posonly
    if drop_first and params:
        params = params[1:]
        posonly = max(0, posonly - 1)
        n_defaults = min(n_defaults, len(params))
    npos = len(call.args)
    if npos > len(params) and not sig.vararg:
        return False
    keywords = [k.arg for k in call.keywords]
    allowed = set(params[posonly:]) | set(sig.kwonly)
    if not sig.kwarg and any(k not in allowed for k in keywords):
        return False
    provided = set(params[:npos]) | set(keywords)
    required = params[: len(params) - n_defaults]
    if any(p not in provided for p in required):
        return False
    return all(k in provided for k in sig.kwonly_required)


@dataclass
class HardRuleHit:
    kind: str  # "call_mismatch" or "dangling_name"
    site: str  # where the offending use is
    target: str  # the changed function's site, or the removed name
    line: int

    def to_dict(self) -> dict:
        return {"kind": self.kind, "site": self.site, "target": self.target, "line": self.line}


def changed_signatures(edited_paths: Iterable[str], old: Dict[str, ModuleIndex],
                       new: Dict[str, ModuleIndex]) -> Dict[str, Signature]:
    """Function sites (in the patched tree) whose signature the patch changed."""
    changed: Dict[str, Signature] = {}
    for path in edited_paths:
        if path not in old or path not in new:
            continue
        for qual, new_def in new[path].by_qualname.items():
            old_def = old[path].by_qualname.get(qual)
            if old_def is None:
                continue
            a, b = signature_of(old_def.node), signature_of(new_def.node)
            if a is not None and b is not None and a != b:
                changed[new_def.site] = b
    return changed


def _top_level_names(index: ModuleIndex) -> Set[str]:
    names: Set[str] = set()
    if index.tree is None:
        return names
    for node in index.tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def removed_names(edited_paths: Iterable[str], old: Dict[str, ModuleIndex],
                  new: Dict[str, ModuleIndex]) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Top-level names and methods (class site -> names) present before the patch but not after."""
    top: Dict[str, Set[str]] = {}
    methods: Dict[str, Set[str]] = {}
    for path in edited_paths:
        if path not in old:
            continue
        before = _top_level_names(old[path])
        after = _top_level_names(new[path]) if path in new else set()
        gone = before - after
        if gone:
            top[path] = gone
        if path in new:
            for d in old[path].defs:
                if d.kind == "function" and d.class_site and d.qualname not in new[path].by_qualname:
                    cls_qual = d.qualname.rsplit(".", 1)[0]
                    cls_new = new[path].by_qualname.get(cls_qual)
                    if cls_new is not None:
                        methods.setdefault(cls_new.site, set()).add(d.name)
    return top, methods


def bound_names(node: ast.AST) -> Set[str]:
    """Names a function, class body or module binds itself (parameters, assignments, imports)."""
    names: Set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = node.args
        for x in list(getattr(a, "posonlyargs", [])) + list(a.args) + list(a.kwonlyargs):
            names.add(x.arg)
        for x in (a.vararg, a.kwarg):
            if x is not None:
                names.add(x.arg)
    for sub in own_nodes(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            names.add(sub.id)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(sub.name)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def hard_rule_hits(model: RepoModel, changed: Dict[str, Signature],
                   gone_top: Dict[str, Set[str]], gone_methods: Dict[str, Set[str]]) -> List[HardRuleHit]:
    hits: List[HardRuleHit] = []
    for path, index in model.modules.items():
        local_defs = _top_level_names(index)
        for site, node, class_site in caller_units(index):
            bound = bound_names(node) | local_defs
            for sub in own_nodes(node):
                if changed and isinstance(sub, ast.Call):
                    for target in model.resolve_call(sub, path, class_site, allow_fallback=False):
                        sig = changed.get(target.site)
                        if sig is None:
                            continue
                        is_method = target.class_site is not None and "staticmethod" not in target.decorators
                        if not call_compatible(sub, sig, drop_first=is_method):
                            hits.append(HardRuleHit("call_mismatch", site, target.site, sub.lineno))
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    if sub.id in gone_top.get(path, set()) and sub.id not in bound:
                        hits.append(HardRuleHit("dangling_name", site, f"{path}::{sub.id}", sub.lineno))
                    entry = model.imports.get(path, {}).get(sub.id)
                    if entry and entry[1] is not None:
                        target_path = model.module_path(entry[0])
                        if target_path and entry[1] in gone_top.get(target_path, set()):
                            hits.append(HardRuleHit("dangling_name", site, f"{target_path}::{entry[1]}", sub.lineno))
                elif isinstance(sub, ast.ImportFrom):
                    module = model._resolve_module(path, sub.module, sub.level or 0)
                    target_path = model.module_path(module) if module else None
                    for alias in sub.names:
                        if target_path and alias.name in gone_top.get(target_path, set()):
                            hits.append(HardRuleHit("dangling_name", site, f"{target_path}::{alias.name}", sub.lineno))
                elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                    if sub.value.id in ("self", "cls") and class_site in gone_methods:
                        if sub.attr in gone_methods[class_site] and not model.find_method(class_site, sub.attr):
                            hits.append(HardRuleHit("dangling_name", site, f"{class_site}.{sub.attr}", sub.lineno))
                    entry = model.imports.get(path, {}).get(sub.value.id)
                    if entry and entry[1] is None:
                        target_path = model.module_path(entry[0])
                        if target_path and sub.attr in gone_top.get(target_path, set()):
                            hits.append(HardRuleHit("dangling_name", site, f"{target_path}::{sub.attr}", sub.lineno))
    unique: Dict[Tuple[str, str, str, int], HardRuleHit] = {}
    for h in hits:
        unique.setdefault((h.kind, h.site, h.target, h.line), h)
    return list(unique.values())


def coupling_scores(refs: Dict[str, Set[str]], candidates: Iterable[str], strong: Set[str],
                    weak: Set[str], max_df: float = 0.2) -> Dict[str, Tuple[float, List[str]]]:
    """Coupling value in [0, 1] and the coupled names, per candidate.

    ``strong`` names (removed, renamed, signature-changed) count 1, ``weak``
    names (newly added) count 0.5; value = min(1, total / 2). Names used by more
    than ``max_df`` of all sites are ignored as too common.
    """
    n_sites = max(1, len(refs))
    df: Counter = Counter()
    for names in refs.values():
        df.update(names & (strong | weak))
    common = {n for n, f in df.items() if n_sites >= 10 and f / n_sites > max_df}
    strong = strong - common
    weak = weak - common - strong
    out: Dict[str, Tuple[float, List[str]]] = {}
    for site in candidates:
        names = refs.get(site, set())
        s_hit = sorted(names & strong)
        w_hit = sorted(names & weak)
        if s_hit or w_hit:
            out[site] = (min(1.0, (len(s_hit) + 0.5 * len(w_hit)) / 2.0), s_hit + w_hit)
    return out
