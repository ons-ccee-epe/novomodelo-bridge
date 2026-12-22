"""Derive file-level lineage from the code: output path -> deck sources read.

Walks a track's ``pipeline.py`` for ``writer.write_json`` / ``write_parquet``
sites, follows each written value back through the assignments that produced
it to the converter calls, and collects the ``case.<file>`` attributes (and,
on the DECOMP track, the ``dadger.<xx>()`` / ``dadgnl.<xx>()`` register calls)
those converters reach transitively within the track package.

The trace under-approximates on purpose: the gate built on this
(``documented ⊇ traced``) must never fail on a read the output does not
have. A written value the rules below cannot attribute leaves its output
untraced, reported as absent, not empty. A value that reaches a write
site through a tuple unpack cannot be attributed, because it would get
the reads of every sibling it was produced with, unless the unpacked
call is followed by position. The rules:

- ``a, b = f(...)``, with ``f`` a function of the pipeline module whose
  only return is a tuple literal of the same length, gives each name the
  flow of its position's element through ``f``'s own assignments.
- ``<param>.<field>`` anywhere in a written value, with the parameter
  annotated by a frozen dataclass the pipeline module defines and
  constructs once, follows the ``<field>=`` keyword of that constructor
  call through the constructing function's own assignments. The bare
  parameter contributes nothing.
- ``plant_keyed_boundary(...).<field>``, read from the call or from a
  name assigned from it, takes the flow of the arguments that feed that
  field in ``_BOUNDARY_FEEDS``. The whole result contributes nothing.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from itertools import takewhile
from pathlib import Path

from .model import REPO_ROOT, registers

SRC = REPO_ROOT / "src" / "novomodelo_bridge"
Token = tuple[str, str | None]
_Producers = dict[str, set[tuple[str, str]] | None]

# ``NewaveCase`` / ``DecompCase`` properties that are not deck files themselves
# but derive from them; the tracer expands each to the files it reads.
_DERIVED: dict[str, dict[str, tuple[Token, ...]]] = {
    "newave": {
        "active_hydros": (("confhd", None), ("hidr", None), ("exph", None)),
        "active_hydro_codes": (("confhd", None), ("hidr", None), ("exph", None)),
        "plants": (("confhd", None), ("hidr", None), ("exph", None)),
        "hydro_registry": (("hidr", None),),
        "id_map": (
            ("confhd", None),
            ("hidr", None),
            ("exph", None),
            ("conft", None),
            ("sistema", None),
        ),
        "hydro_plants": (("confhd", None),),
        "thermal_plants": (("conft", None),),
        "interchange_limits": (("sistema", None),),
        "horizon": (("dger", None),),
        "fpha_enabled": (("dger", None),),
        "switches": (("dger", None),),
        "pumping_related_codes": (("estacao_bombeamento", None), ("dger", None)),
        "fictitious_codes": (
            ("confhd", None),
            ("hidr", None),
            ("exph", None),
            ("estacao_bombeamento", None),
            ("dger", None),
        ),
        "displaced_fictitious": (
            ("confhd", None),
            ("hidr", None),
            ("exph", None),
            ("estacao_bombeamento", None),
            ("dger", None),
        ),
        "exph_expansions": (("exph", None),),
    },
    "decomp": {
        "id_map": (("dadger", "SB"), ("dadger", "CT"), ("dadger", "UH")),
        "calendar": (("dadger", "DP"),),
        "start_date": (("dadger", "DP"),),
    },
}
# ``case.files.<attr>`` reads that are not files-dataclass fields.
_FILES_ATTR: dict[str, dict[str, Token]] = {
    "newave": {},
    "decomp": {},
}
_RECEIVERS = {"dadger": "dadger", "dg": "dadger", "dadgnl": "dadgnl", "gnl": "dadgnl"}
_BOUNDARY_FUNCTION = (
    "novomodelo_bridge.novomodelo.boundary_conditions.plant_keyed_boundary"
)
# ``plant_keyed_boundary`` parameter, in signature order -> the ``BoundaryFiles``
# fields it feeds. Never list ``stages`` for ``boundary_conditions`` (it is only
# a stage-id offset there) nor ``post_study`` for ``stages`` (the only flow the
# trace sees into the calendars carries thermal ids they do not read).
_BOUNDARY_FEEDS: dict[str, tuple[str, ...]] = {
    "initial_conditions": ("boundary_conditions",),
    "post_study": ("boundary_conditions",),
    "stages": ("stages",),
}
_BOUNDARY_FIELDS = {name for fed in _BOUNDARY_FEEDS.values() for name in fed}


@dataclass
class _Package:
    track: str
    modules: dict[str, ast.Module]
    imports: dict[str, dict[str, str]] = field(default_factory=dict)
    functions: dict[str, dict[str, ast.FunctionDef]] = field(default_factory=dict)
    cache: dict[tuple[str, str], set[Token]] = field(default_factory=dict)
    registers: dict[str, set[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, mod in self.modules.items():
            self.imports[name] = _imports(mod)
            self.functions[name] = {
                n.name: n for n in mod.body if isinstance(n, ast.FunctionDef)
            }
        if self.track == "decomp":
            self.registers = {k: set(v) for k, v in registers().items()}

    def resolve(self, module: str, func: ast.AST) -> tuple[str, str] | None:
        """``(module, function)`` for a call target inside the track package."""
        if isinstance(func, ast.Name):
            if func.id in self.functions[module]:
                return (module, func.id)
            target = self.imports[module].get(func.id)
            if target and "." in target:
                mod, fn = target.rsplit(".", 1)
                if fn in self.functions.get(mod, {}):
                    return (mod, fn)
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            target = self.imports[module].get(func.value.id)
            if target in self.modules and func.attr in self.functions[target]:
                return (target, func.attr)
        return None

    def reads(self, module: str, fn: str, stack: frozenset = frozenset()) -> set[Token]:
        key = (module, fn)
        if key in self.cache:
            return self.cache[key]
        if key in stack:
            return set()
        stack = stack | {key}
        out: set[Token] = set()
        derived = _DERIVED[self.track]
        files_attr = _FILES_ATTR[self.track]
        for node in ast.walk(self.functions[module][fn]):
            if isinstance(node, ast.Attribute):
                base = node.value
                if isinstance(base, ast.Name) and base.id == "case":
                    if node.attr == "files":
                        continue
                    if node.attr in derived:
                        out.update(derived[node.attr])
                    else:
                        out.add((node.attr, None))
                elif (
                    isinstance(base, ast.Attribute)
                    and isinstance(base.value, ast.Name)
                    and base.value.id == "case"
                    and base.attr == "files"
                ):
                    out.add(files_attr.get(node.attr, (node.attr, None)))
            if isinstance(node, ast.Attribute) and self.registers:
                recv = node.value
                recv_name = (
                    recv.id
                    if isinstance(recv, ast.Name)
                    else recv.attr
                    if isinstance(recv, ast.Attribute)
                    else ""
                )
                file = _RECEIVERS.get(recv_name)
                if file and node.attr.upper() in self.registers[file]:
                    out.add((file, node.attr.upper()))
            if isinstance(node, ast.Call):
                self._of_type_register(node, out)
                target = self.resolve(module, node.func)
                if target:
                    out |= self.reads(*target, stack)
        self.cache[key] = out
        return out

    def _of_type_register(self, call: ast.Call, out: set[Token]) -> None:
        """``dadger.data.of_type(AR)``: a register read through its model class."""
        if not self.registers or not isinstance(call.func, ast.Attribute):
            return
        if call.func.attr != "of_type" or not call.args:
            return
        file = _RECEIVERS.get(_root_name(call.func.value))
        arg = call.args[0]
        if file and isinstance(arg, ast.Name) and arg.id[:2] in self.registers[file]:
            out.add((file, arg.id[:2]))


def _root_name(node: ast.AST) -> str:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _imports(mod: ast.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for node in ast.walk(mod):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                out[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out[alias.asname or alias.name] = alias.name
    return out


def _load(track: str) -> _Package:
    modules: dict[str, ast.Module] = {}
    for path in sorted((SRC / track).rglob("*.py")):
        rel = path.relative_to(SRC.parent).with_suffix("").as_posix()
        name = rel.replace("/", ".").removesuffix(".__init__")
        modules[name] = ast.parse(path.read_text(encoding="utf-8"))
    return _Package(track, modules)


def _key_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _boundary_inputs(call: ast.Call, attr: str) -> list[ast.expr]:
    """The arguments of a ``plant_keyed_boundary`` call that feed the *attr* field of its result."""
    # No position after a starred argument is known.
    positional = takewhile(lambda arg: not isinstance(arg, ast.Starred), call.args)
    bound = dict(zip(_BOUNDARY_FEEDS, positional))
    bound |= {kw.arg: kw.value for kw in call.keywords if kw.arg}
    return [
        bound[param]
        for param, fed in _BOUNDARY_FEEDS.items()
        if attr in fed and param in bound
    ]


@dataclass(frozen=True)
class _Flow:
    """Follows written values back to converter functions through the
    assignments of one pipeline module."""

    pkg: _Package
    module: str

    def converters(
        self, expr: ast.AST, producers: _Producers
    ) -> set[tuple[str, str]] | None:
        """Converter functions whose results reach *expr*; ``None`` when a
        value on the way came out of a tuple unpack and cannot be attributed."""
        found: set[tuple[str, str]] = set()
        pending = [expr]
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Attribute) and (
                call := self._boundary_call(node.value)
            ):
                pending.extend(_boundary_inputs(call, node.attr))
                continue
            if self._boundary_call(node):
                continue
            if isinstance(node, ast.Call):
                target = self.pkg.resolve(self.module, node.func)
                if target:
                    found.add(target)
            key = _key_of(node)
            if key in producers:
                known = producers[key]
                if known is None:
                    return None
                found |= known
            pending.extend(ast.iter_child_nodes(node))
        return found

    def record(self, node: ast.AST, producers: _Producers) -> None:
        if not (
            isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None
        ):
            return
        value = self.converters(node.value, producers)
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Tuple):
                positions = self._positions(node.value, len(target.elts))
                for index, leaf in enumerate(target.elts):
                    key = _key_of(leaf)
                    if key:
                        producers[key] = None if positions is None else positions[index]
                continue
            key = _key_of(target)
            if key:
                producers[key] = value
                if isinstance(target, ast.Name) and self._boundary_call(node.value):
                    for name in _BOUNDARY_FIELDS:
                        producers[f"{key}.{name}"] = self.converters(
                            ast.Attribute(node.value, name, ast.Load()), producers
                        )

    def own_assignments(self, fn: ast.FunctionDef) -> _Producers:
        """What each name or attribute assigned in *fn* takes its value from."""
        producers: _Producers = {}
        for node in ast.walk(fn):
            self.record(node, producers)
        return producers

    def _boundary_call(self, node: ast.AST) -> ast.Call | None:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and self.pkg.imports[self.module].get(node.func.id) == _BOUNDARY_FUNCTION
        ):
            return node
        return None

    def _positions(
        self, value: ast.AST, width: int
    ) -> list[set[tuple[str, str]] | None] | None:
        """Converters behind each element of the tuple that *value* unpacks, when
        *value* calls a function of the pipeline module whose only return is a
        tuple literal of *width* elements."""
        if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)):
            return None
        fn = self.pkg.functions[self.module].get(value.func.id)
        if fn is None:
            return None
        returns = [node for node in ast.walk(fn) if isinstance(node, ast.Return)]
        if len(returns) != 1 or not isinstance(returns[0].value, ast.Tuple):
            return None
        elements = returns[0].value.elts
        if len(elements) != width or any(
            isinstance(element, ast.Starred) for element in elements
        ):
            return None
        own = self.own_assignments(fn)
        return [self.converters(element, own) for element in elements]


def _frozen_dataclass_builders(
    mod: ast.Module,
) -> dict[str, tuple[ast.FunctionDef, ast.Call]]:
    """Per module-level ``@dataclass(frozen=True)`` class that the module's
    top-level functions construct exactly once: that function and call."""
    frozen = {
        node.name
        for node in mod.body
        if isinstance(node, ast.ClassDef)
        for deco in node.decorator_list
        if isinstance(deco, ast.Call)
        and isinstance(deco.func, ast.Name)
        and deco.func.id == "dataclass"
        and any(
            kw.arg == "frozen"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in deco.keywords
        )
    }
    sites: dict[str, list[tuple[ast.FunctionDef, ast.Call]]] = {}
    for fn in mod.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in frozen
            ):
                sites.setdefault(node.func.id, []).append((fn, node))
    return {name: found[0] for name, found in sites.items() if len(found) == 1}


def _field_producers(
    fn: ast.FunctionDef,
    builders: dict[str, tuple[ast.FunctionDef, ast.Call]],
    flow: _Flow,
) -> _Producers:
    """``<param>.<field>`` -> the converters behind it, for each parameter of
    *fn* annotated with a class in *builders*. The bare parameter maps to
    nothing, so no flow of the same name from another function reaches it."""
    out: _Producers = {}
    for param in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]:
        annotation = param.annotation
        if not (isinstance(annotation, ast.Name) and annotation.id in builders):
            continue
        builder, call = builders[annotation.id]
        own = flow.own_assignments(builder)
        out[param.arg] = set()
        for keyword in call.keywords:
            if keyword.arg:
                out[f"{param.arg}.{keyword.arg}"] = flow.converters(keyword.value, own)
    return out


def trace(track: str) -> dict[str, set[Token]]:
    """``{output path: tokens}`` for every write site the trace could attribute.

    A write whose value could not be followed back to a converter is absent
    from the result (never mapped to an empty set).
    """
    pkg = _load(track)
    pipeline = f"novomodelo_bridge.{track}.pipeline"
    mod = pkg.modules[pipeline]

    flow = _Flow(pkg, pipeline)
    builders = _frozen_dataclass_builders(mod)
    producers: _Producers = {}
    writes: dict[str, set[tuple[str, str]] | None] = {}
    for fn in mod.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        fields = _field_producers(fn, builders, flow)
        for node in ast.walk(fn):
            flow.record(node, producers)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("write_json", "write_parquet")
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Constant)
            ):
                writes[str(node.args[0].value)] = flow.converters(
                    node.args[1], {**producers, **fields}
                )

    result: dict[str, set[Token]] = {}
    for path, funcs in writes.items():
        if not funcs:
            continue
        tokens: set[Token] = set()
        for module, fn in funcs:
            tokens |= pkg.reads(module, fn)
        if tokens:
            result[path] = tokens
    return result


def write_sites(track: str) -> set[str]:
    """Every constant output path a track's pipeline writes."""
    mod = ast.parse(
        (SRC / track / "pipeline.py").read_text(encoding="utf-8"),
    )
    return {
        str(node.args[0].value)
        for node in ast.walk(mod)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("write_json", "write_parquet")
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }


def pipeline_path(track: str) -> Path:
    return SRC / track / "pipeline.py"
