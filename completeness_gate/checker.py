"""The completeness checker (paper, Section 3.1).

Given the repository at its base commit and a submitted diff, the checker
ranks every unedited site as a possible missing edit and decides whether the
patch looks incomplete:

    fired = (a hard rule triggers) or (best fused score >= tau)

Fusion is reciprocal rank fusion over the three signals. With the default
``fusion="weighted"`` each term is multiplied by the signal's value in [0, 1]:

    score(c) = sum over signals s of value_s(c) / (k + rank_s(c))

``fusion="rrf"`` drops the value factor (plain RRF). ``tau`` must be
calibrated on complete reference fixes (see ``validate.py``); until then it is
infinite and only the hard rules can fire.

Command line:

    python -m completeness_gate check --repo REPO_DIR --diff fix.diff --tau 0.03
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .diffs import PatchError
from .graph import RepoModel, build_call_graph, load_external_edges
from .repo import extract_snapshot, is_test_path, load_python_files
from .signals import (HardRuleHit, TfIdf, changed_signatures, coupling_scores, diff_identifiers,
                      hard_rule_hits, removed_names, site_references, site_texts, text_tokens)
from .sites import ModuleIndex, PatchSites, sites_touched

SIGNALS = ("graph", "coupling", "text")


@dataclass
class CheckerConfig:
    tau: float = math.inf
    k: int = 60
    max_hops: int = 2
    fusion: str = "weighted"  # "weighted" or "rrf"
    top_n: int = 5
    reserved_other_file: int = 2
    exclude_tests: bool = True
    ignore_imports: bool = True
    use_hard_rules: bool = True
    signals: Tuple[str, ...] = SIGNALS
    fallback_cap: int = 8
    coupling_max_df: float = 0.2
    min_text: float = 0.05

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["tau"] = None if math.isinf(self.tau) else self.tau
        d["signals"] = list(self.signals)
        return d


@dataclass
class Candidate:
    site: str
    score: float
    values: Dict[str, float]
    ranks: Dict[str, float]
    coupled_names: List[str]
    hops: Optional[int]
    other_file: bool

    def to_dict(self) -> dict:
        return {
            "site": self.site, "score": round(self.score, 6),
            "values": {k: round(v, 4) for k, v in self.values.items()},
            "ranks": self.ranks, "coupled_names": self.coupled_names,
            "hops": self.hops, "other_file": self.other_file,
        }


@dataclass
class CheckResult:
    fired: bool
    reason: str  # "hard_rule", "score", "none", "no_edit" or "patch_error"
    edited_sites: List[str] = field(default_factory=list)
    top: List[Candidate] = field(default_factory=list)
    top_score: float = 0.0
    hard_rule_hits: List[HardRuleHit] = field(default_factory=list)
    candidates: List[Candidate] = field(default_factory=list)
    error: Optional[str] = None

    def locations(self, n: int = 3) -> List[str]:
        return [c.site for c in self.top[:n]]

    def to_dict(self, include_candidates: bool = False) -> dict:
        d = {
            "fired": self.fired, "reason": self.reason, "edited_sites": self.edited_sites,
            "top_score": round(self.top_score, 6), "top": [c.to_dict() for c in self.top],
            "hard_rule_hits": [h.to_dict() for h in self.hard_rule_hits], "error": self.error,
        }
        if include_candidates:
            d["candidates"] = [c.to_dict() for c in self.candidates]
        return d


# ---- index cache: the same unchanged files are parsed once ------------------------
_INDEX_CACHE: Dict[Tuple[str, int, int], ModuleIndex] = {}


def _index(path: str, text: str) -> ModuleIndex:
    key = (path, len(text), hash(text))
    hit = _INDEX_CACHE.get(key)
    if hit is None:
        if len(_INDEX_CACHE) > 50000:
            _INDEX_CACHE.clear()
        hit = _INDEX_CACHE[key] = ModuleIndex(path, text)
    return hit


def _modules(files: Dict[str, str], exclude_tests: bool) -> Dict[str, ModuleIndex]:
    return {p: _index(p, t) for p, t in files.items()
            if p.endswith(".py") and not (exclude_tests and is_test_path(p))}


# ---- fusion -----------------------------------------------------------------------
def _average_ranks(values: Dict[str, float]) -> Dict[str, float]:
    """1-based ranks by value (descending); ties share their average rank."""
    ordered = sorted(values.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: Dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for m in range(i, j + 1):
            ranks[ordered[m][0]] = avg
        i = j + 1
    return ranks


def fuse(raw: Dict[str, Dict[str, float]], signals: Sequence[str], k: int,
         fusion: str) -> Dict[str, Tuple[float, Dict[str, float]]]:
    """Fused score and per-signal ranks for every candidate with any positive signal."""
    ranks_by_signal = {
        s: _average_ranks({c: v[s] for c, v in raw.items() if v.get(s, 0.0) > 0.0}) for s in signals
    }
    out: Dict[str, Tuple[float, Dict[str, float]]] = {}
    for c, values in raw.items():
        score = 0.0
        ranks: Dict[str, float] = {}
        for s in signals:
            r = ranks_by_signal[s].get(c)
            if r is None:
                continue
            ranks[s] = r
            weight = values[s] if fusion == "weighted" else 1.0
            score += weight / (k + r)
        if score > 0:
            out[c] = (score, ranks)
    return out


def select_top(ordered: List[Candidate], top_n: int, reserved: int) -> List[Candidate]:
    """Top ``top_n`` by score, with up to ``reserved`` slots kept for other files."""
    top = list(ordered[:top_n])
    want = min(reserved, sum(1 for c in ordered if c.other_file))
    have = sum(1 for c in top if c.other_file)
    if want > have:
        extra = [c for c in ordered[top_n:] if c.other_file][: want - have]
        same_file = [c for c in top if not c.other_file]
        drop = {id(c) for c in same_file[len(same_file) - len(extra):]} if extra else set()
        top = [c for c in top if id(c) not in drop] + extra
        top.sort(key=lambda c: (-c.score, c.site))
    return top


# ---- the check --------------------------------------------------------------------
def check_patch(base_files: Dict[str, str], patch, config: Optional[CheckerConfig] = None,
                external_edges: Optional[Iterable[Tuple[str, str]]] = None,
                keep_candidates: bool = False) -> CheckResult:
    """Run the checker on ``patch`` (diff text or parsed FilePatch list) against ``base_files``."""
    cfg = config or CheckerConfig()
    try:
        ps: PatchSites = sites_touched(base_files, patch, cfg.exclude_tests, cfg.ignore_imports)
    except PatchError as exc:
        return CheckResult(False, "patch_error", error=str(exc))
    edited = sorted(ps.sites)
    if not edited:
        return CheckResult(False, "no_edit")

    new_modules = _modules(ps.patched_files, cfg.exclude_tests)
    old_modules = {p: _index(p, base_files[p]) for p in ps.edited_paths if p in base_files}
    model = RepoModel(new_modules, fallback_cap=cfg.fallback_cap)
    graph = build_call_graph(model)
    for a, b in external_edges or ():
        graph.add_edge(a, b)

    texts = site_texts(new_modules)
    candidates = [s for s in texts if s not in ps.sites]
    edited_paths = {s.split("::", 1)[0] for s in edited}

    removed_text: List[str] = []
    added_text: List[str] = []
    for applied in ps.applied:
        if cfg.exclude_tests and is_test_path(applied.path):
            continue
        old_lines = base_files.get(applied.old_path, "").splitlines() if applied.old_path else []
        new_lines = applied.new_text.splitlines()
        for hunk_removed, hunk_added in zip(applied.removed, applied.added):
            removed_text.extend(old_lines[ln - 1] for ln in hunk_removed if 0 < ln <= len(old_lines))
            added_text.extend(new_lines[ln - 1] for ln in hunk_added if 0 < ln <= len(new_lines))

    raw: Dict[str, Dict[str, float]] = {c: {s: 0.0 for s in SIGNALS} for c in candidates}
    hops = graph.hops_from(ps.sites, cfg.max_hops)
    for c in candidates:
        h = hops.get(c)
        if h is not None:
            raw[c]["graph"] = 1.0 if h == 1 else 0.5

    tfidf = TfIdf({s: text_tokens(t) for s, t in texts.items()})
    query = text_tokens("\n".join(removed_text + added_text))
    for c, sim in tfidf.similarities(query).items():
        if c in raw and sim >= cfg.min_text:
            raw[c]["text"] = sim

    changed = changed_signatures(ps.edited_paths, old_modules, new_modules)
    gone_top, gone_methods = removed_names(ps.edited_paths, old_modules, new_modules)
    removed_ids, added_ids = diff_identifiers("\n".join(removed_text), "\n".join(added_text))
    strong = set(removed_ids)
    strong |= {site.rsplit("::", 1)[-1].split(".")[-1] for site in changed}
    for names in gone_top.values():
        strong |= names
    for names in gone_methods.values():
        strong |= names
    coupled = coupling_scores(site_references(new_modules), candidates, strong, set(added_ids),
                              cfg.coupling_max_df)
    for c, (value, _) in coupled.items():
        raw[c]["coupling"] = value

    fused = fuse(raw, cfg.signals, cfg.k, cfg.fusion)
    ordered = [
        Candidate(site, score, {s: raw[site][s] for s in SIGNALS}, ranks,
                  coupled.get(site, (0.0, []))[1], hops.get(site),
                  site.split("::", 1)[0] not in edited_paths)
        for site, (score, ranks) in fused.items()
    ]
    ordered.sort(key=lambda c: (-c.score, -c.values.get("text", 0.0), c.site))
    top = select_top(ordered, cfg.top_n, cfg.reserved_other_file)
    top_score = ordered[0].score if ordered else 0.0

    hits = hard_rule_hits(model, changed, gone_top, gone_methods) if cfg.use_hard_rules else []
    if hits:
        fired, reason = True, "hard_rule"
    elif top_score >= cfg.tau:
        fired, reason = True, "score"
    else:
        fired, reason = False, "none"
    return CheckResult(fired, reason, edited, top, top_score, hits,
                       ordered if keep_candidates else [], None)


# ---- command line -----------------------------------------------------------------
def _load_repo(args) -> Dict[str, str]:
    if args.repo:
        return load_python_files(args.repo)
    root = extract_snapshot(args.snapshot, args.cache)
    return load_python_files(root)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check whether a patch looks incomplete.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", help="repository directory at the base commit")
    src.add_argument("--snapshot", help="snapshot archive (.tgz) of the repository")
    parser.add_argument("--cache", default=".snapshot_cache", help="where snapshots are extracted")
    parser.add_argument("--diff", required=True, help="unified diff file ('-' for stdin)")
    parser.add_argument("--tau", type=float, default=math.inf, help="fused-score threshold")
    parser.add_argument("--fusion", choices=("weighted", "rrf"), default="weighted")
    parser.add_argument("--graph-json", help="released call graph to merge in")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)

    files = _load_repo(args)
    diff = sys.stdin.read() if args.diff == "-" else open(args.diff, encoding="utf-8").read()
    edges = load_external_edges(args.graph_json) if args.graph_json else None
    result = check_patch(files, diff, CheckerConfig(tau=args.tau, fusion=args.fusion), edges)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(f"fired: {result.fired} ({result.reason})")
        print(f"edited sites: {', '.join(result.edited_sites) or '-'}")
        print(f"best fused score: {result.top_score:.4f}")
        for h in result.hard_rule_hits:
            print(f"hard rule {h.kind}: {h.site} -> {h.target} (line {h.line})")
        for c in result.top:
            print(f"  {c.score:.4f}  {c.site}  {c.values}")
        if result.error:
            print(f"error: {result.error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
