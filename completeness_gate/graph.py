"""A static call graph over sites, built from syntax trees.

Resolution is name-based and deliberately simple:

* ``f(...)``: a top-level definition named ``f`` in the same module, else the
  one an import binds to ``f``, else every top-level definition named ``f`` in
  the repository (only if there are at most ``fallback_cap`` of them).
  Calling a class also links its ``__init__``.
* ``self.m(...)`` / ``cls.m(...)``: method ``m`` of the enclosing class or of a
  base class found by name.
* ``super().m(...)``: method ``m`` of a base class.
* ``mod.f(...)`` where ``mod`` is an imported module: its top-level ``f``.
* ``x.m(...)`` otherwise: every method or function named ``m`` (only if at
  most ``fallback_cap``).

Overrides are linked too: a method and the method of the same name in a base
class. Edges are used undirected. Graphs released with the testbed can be
merged in with :func:`load_external_edges`.
"""

from __future__ import annotations

import ast
import json
from collections import defaultdict, deque
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

from .sites import Definition, ModuleIndex, module_site

_NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def own_nodes(root: ast.AST) -> Iterator[ast.AST]:
    """Walk ``root``'s body without entering nested functions or classes."""
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, _NESTED):
            continue
        stack.extend(ast.iter_child_nodes(node))


def module_name_for(path: str) -> str:
    parts = path[:-3].split("/") if path.endswith(".py") else path.split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


class RepoModel:
    """Definitions, imports and class hierarchy of a set of modules."""

    def __init__(self, modules: Dict[str, ModuleIndex], fallback_cap: int = 8):
        self.modules = modules
        self.fallback_cap = fallback_cap
        self.defs: Dict[str, Definition] = {}
        self.by_name: Dict[str, List[Definition]] = defaultdict(list)
        self.top_level: Dict[Tuple[str, str], Definition] = {}
        self.methods: Dict[str, Dict[str, Definition]] = defaultdict(dict)  # class site -> name -> def
        self.class_bases: Dict[str, List[str]] = {}
        self.imports: Dict[str, Dict[str, Tuple[str, Optional[str]]]] = {}  # path -> local -> (module, name)
        self.path_for_module: Dict[str, str] = {}
        for path in modules:
            name = module_name_for(path)
            self.path_for_module[name] = path
            if name.startswith("src."):
                self.path_for_module[name[4:]] = path
            if name.startswith("lib."):
                self.path_for_module[name[4:]] = path
        for path, index in modules.items():
            self.imports[path] = self._collect_imports(path, index)
            for d in index.defs:
                self.defs[d.site] = d
                self.by_name[d.name].append(d)
                if "." not in d.qualname:
                    self.top_level[(path, d.name)] = d
                if d.class_site is not None and d.kind == "function":
                    self.methods[d.class_site][d.name] = d
        for site, d in self.defs.items():
            if d.kind == "class":
                self.class_bases[site] = self._resolve_bases(d)

    # ---- imports -------------------------------------------------------------
    def _resolve_module(self, path: str, module: Optional[str], level: int) -> Optional[str]:
        if level:
            base = module_name_for(path).split(".")
            if not path.endswith("__init__.py"):
                base = base[:-1]
            base = base[: len(base) - (level - 1)] if level > 1 else base
            module = ".".join(base + ([module] if module else []))
        return module

    def _collect_imports(self, path: str, index: ModuleIndex) -> Dict[str, Tuple[str, Optional[str]]]:
        table: Dict[str, Tuple[str, Optional[str]]] = {}
        if index.tree is None:
            return table
        for node in ast.walk(index.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    table[local] = (alias.name if alias.asname else alias.name.split(".")[0], None)
            elif isinstance(node, ast.ImportFrom):
                module = self._resolve_module(path, node.module, node.level or 0)
                if module is None:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    table[alias.asname or alias.name] = (module, alias.name)
        return table

    def module_path(self, module: str) -> Optional[str]:
        if module in self.path_for_module:
            return self.path_for_module[module]
        for name, path in self.path_for_module.items():  # tolerate package prefixes
            if name.endswith("." + module):
                return path
        return None

    def _imported_def(self, path: str, local: str) -> Optional[Definition]:
        entry = self.imports.get(path, {}).get(local)
        if not entry:
            return None
        module, name = entry
        if name is None:
            return None
        target_path = self.module_path(module)
        if target_path is not None and (target_path, name) in self.top_level:
            return self.top_level[(target_path, name)]
        return None

    # ---- classes -------------------------------------------------------------
    def _resolve_bases(self, d: Definition) -> List[str]:
        out: List[str] = []
        node = d.node
        for base in getattr(node, "bases", []):
            name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
            if not name:
                continue
            target = self.top_level.get((d.path, name)) or self._imported_def(d.path, name)
            if target is not None and target.kind == "class":
                out.append(target.site)
                continue
            candidates = [c for c in self.by_name.get(name, []) if c.kind == "class"]
            if 0 < len(candidates) <= self.fallback_cap:
                out.extend(c.site for c in candidates)
        return out

    def ancestors(self, class_site: str) -> List[str]:
        seen: List[str] = []
        queue = deque(self.class_bases.get(class_site, []))
        while queue:
            c = queue.popleft()
            if c in seen or c == class_site:
                continue
            seen.append(c)
            queue.extend(self.class_bases.get(c, []))
        return seen

    def find_method(self, class_site: str, name: str, include_self: bool = True) -> List[Definition]:
        chain = ([class_site] if include_self else []) + self.ancestors(class_site)
        for c in chain:
            m = self.methods.get(c, {}).get(name)
            if m is not None:
                return [m]
        return []

    # ---- calls ---------------------------------------------------------------
    def resolve_call(self, call: ast.Call, path: str, class_site: Optional[str],
                     allow_fallback: bool = True) -> List[Definition]:
        """Definitions a call may reach. Without ``allow_fallback`` only precise resolutions count."""
        func = call.func
        targets: List[Definition] = []
        if isinstance(func, ast.Name):
            name = func.id
            d = self.top_level.get((path, name)) or self._imported_def(path, name)
            if d is not None:
                targets.append(d)
            elif allow_fallback:
                candidates = [c for c in self.by_name.get(name, []) if "." not in c.qualname]
                if 0 < len(candidates) <= self.fallback_cap:
                    targets.extend(candidates)
        elif isinstance(func, ast.Attribute):
            attr, value = func.attr, func.value
            if isinstance(value, ast.Name) and value.id in ("self", "cls") and class_site:
                targets = self.find_method(class_site, attr)
            elif (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                  and value.func.id == "super" and class_site):
                targets = self.find_method(class_site, attr, include_self=False)
            elif isinstance(value, ast.Name) and value.id in self.imports.get(path, {}):
                module, name = self.imports[path][value.id]
                full = module if name is None else f"{module}.{name}"
                target_path = self.module_path(full)
                if target_path is not None and (target_path, attr) in self.top_level:
                    targets = [self.top_level[(target_path, attr)]]
            if not targets and allow_fallback:
                candidates = self.by_name.get(attr, [])
                if 0 < len(candidates) <= self.fallback_cap:
                    targets = list(candidates)
        out: List[Definition] = []
        for t in targets:
            out.append(t)
            if t.kind == "class":
                init = self.methods.get(t.site, {}).get("__init__")
                if init is not None:
                    out.append(init)
        return out


class CallGraph:
    def __init__(self) -> None:
        self.adj: Dict[str, Set[str]] = defaultdict(set)

    def add_edge(self, a: str, b: str) -> None:
        if a and b and a != b:
            self.adj[a].add(b)
            self.adj[b].add(a)

    def hops_from(self, sources: Iterable[str], max_hops: int = 2) -> Dict[str, int]:
        """Undirected BFS distance (1..max_hops) from any source; sources themselves excluded."""
        src = set(sources)
        dist: Dict[str, int] = {s: 0 for s in src}
        queue = deque(src)
        while queue:
            node = queue.popleft()
            if dist[node] >= max_hops:
                continue
            for nxt in self.adj.get(node, ()):
                if nxt not in dist:
                    dist[nxt] = dist[node] + 1
                    queue.append(nxt)
        return {k: v for k, v in dist.items() if v > 0}


def caller_units(index: ModuleIndex) -> Iterator[Tuple[str, ast.AST, Optional[str]]]:
    """(site, node, class site) for every function, class body and the module body."""
    if index.tree is None:
        return
    yield module_site(index.path), index.tree, None
    for d in index.defs:
        cls = d.site if d.kind == "class" else d.class_site
        yield d.site, d.node, cls


def build_call_graph(model: RepoModel) -> CallGraph:
    graph = CallGraph()
    for path, index in model.modules.items():
        for site, node, class_site in caller_units(index):
            for sub in own_nodes(node):
                if isinstance(sub, ast.Call):
                    for target in model.resolve_call(sub, path, class_site):
                        graph.add_edge(site, target.site)
    for class_site in model.class_bases:  # overrides
        for name, method in model.methods.get(class_site, {}).items():
            for base_method in model.find_method(class_site, name, include_self=False):
                graph.add_edge(method.site, base_method.site)
    return graph


_SRC_KEYS = ("src", "source", "from", "caller", "u", "head")
_DST_KEYS = ("dst", "target", "to", "callee", "v", "tail")


def load_external_edges(path: str) -> List[Tuple[str, str]]:
    """Edges from a JSON call graph whose node ids are ``path::qualname``.

    Accepts a top-level list of edges or a dict holding one under ``edges``,
    ``links`` or ``calls``; each edge may be a [src, dst, ...] list or a dict
    with source/target keys such as src/dst, source/target or caller/callee.
    Nodes given as integer indexes into a ``nodes`` list are mapped to their ids.
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    nodes = data.get("nodes", []) if isinstance(data, dict) else []
    index_to_id = {i: n.get("id") for i, n in enumerate(nodes) if isinstance(n, dict)}
    edges_raw = data
    if isinstance(data, dict):
        edges_raw = next((data[k] for k in ("edges", "links", "calls") if k in data), [])
    out: List[Tuple[str, str]] = []
    for e in edges_raw or []:
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            a, b = e[0], e[1]
        elif isinstance(e, dict):
            a = next((e[k] for k in _SRC_KEYS if k in e), None)
            b = next((e[k] for k in _DST_KEYS if k in e), None)
        else:
            continue
        a = index_to_id.get(a, a) if isinstance(a, int) else a
        b = index_to_id.get(b, b) if isinstance(b, int) else b
        if isinstance(a, str) and isinstance(b, str):
            out.append((a, b))
    return out
