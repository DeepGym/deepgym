"""Every ``error_type`` name the library writes, found by reading its code without running it.

A name counts when code puts it in an ``error_type`` field, key, keyword or parameter (by
keyword, or by position from the called function's own signature), or compares an
``error_type`` with it. The scan follows a value to its names through constants and local
names, a ``.get`` default, a ``Literal`` hint and the returns of a function, each read in the
module that defines it, or the one it is imported from. Scripts the library writes out as
strings (verifiers, benchmark runners) are parsed and read the same way; text that is not
Python, such as SQL, is matched by ``error_type = 'name'``.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections import defaultdict
from pathlib import Path

import deepgym

FIELD = 'error_type'
SOURCE = Path(deepgym.__file__).parent
_IN_TEXT = re.compile(r"""error_type['"]?\s*[:=]\s*['"](\w+)['"]""")
"""A name set in text that is not Python: SQL, or a script built from pieces."""


def written_error_types() -> set[str]:
    """Every error_type the library's sources, embedded scripts and templates write or compare."""
    trees: list[ast.Module] = []
    names: set[str] = set()
    for path in [*SOURCE.rglob('*.py'), *SOURCE.rglob('*.tmpl')]:
        names |= _parse(path.read_text(encoding='utf-8'), trees)
    package = _Bindings(trees)
    for tree in trees:
        names |= _Module(tree, package).error_types()
    # An error type is a word. This leaves out the kind of value the exported reward script
    # reads for the field (``'text?'`` in ``deepgym.harbor.reward_script.VERDICT_FIELDS``).
    return {name for name in names if name.isidentifier()}


def _parse(text: str, trees: list[ast.Module]) -> set[str]:
    """Add *text*, and every script inside it that mentions error_type, to *trees*.

    Text that does not parse as Python is not added: its names are those ``_IN_TEXT`` finds.
    """
    try:
        tree = ast.parse(textwrap.dedent(text))
    except SyntaxError:
        return set(_IN_TEXT.findall(text))
    trees.append(tree)
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and FIELD in node.value:
            names |= _parse(node.value, trees)
    return names


class _Bindings:
    """What *trees* bind: each name's assigned values, each function's returned values, and
    the position at which each function takes ``error_type``."""

    def __init__(self, trees: list[ast.Module]) -> None:
        self.values: dict[str, list[ast.expr]] = defaultdict(list)
        self.returns: dict[str, list[ast.expr]] = defaultdict(list)
        self.positions: dict[str, set[int]] = defaultdict(set)
        for tree in trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        if isinstance(target, ast.Name):
                            self.values[target.id].append(node.value)
                elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    self._add_function(node)

    def _add_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        params = [arg.arg for arg in [*node.args.posonlyargs, *node.args.args]]
        if params[:1] in (['self'], ['cls']):
            params = params[1:]  # a method's caller does not pass it
        if FIELD in params:
            self.positions[node.name].add(params.index(FIELD))
        self.returns[node.name] += [
            ret.value for ret in ast.walk(node) if isinstance(ret, ast.Return) and ret.value
        ]


class _Module:
    """One parsed module, reading its names in itself first, then in the package."""

    def __init__(self, tree: ast.Module, package: _Bindings) -> None:
        self.tree = tree
        self.package = package
        self.local = _Bindings([tree])
        self.imported = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }

    def error_types(self) -> set[str]:
        """The names this module puts in an error_type, or compares one with."""
        names: set[str] = set()
        for node in ast.walk(self.tree):
            for value in self._error_type_values(node):
                names |= self._strings(value, set())
        return names

    def _error_type_values(self, node: ast.AST) -> list[ast.expr]:
        """The expressions *node* puts in an error_type, or compares with one."""
        match node:
            case ast.Assign(targets=targets, value=value) if any(map(_is_error_type, targets)):
                return [value]
            case ast.AnnAssign(target=target, value=value) if value and _is_error_type(target):
                return [value]
            case ast.Dict(keys=keys, values=values):
                return [value for key, value in zip(keys, values) if _is_field_name(key)]
            case ast.Call(func=func, args=args, keywords=keywords):
                positions = self.package.positions.get(_called_name(func) or '', set())
                by_position = [args[i] for i in sorted(positions) if i < len(args)]
                return [kw.value for kw in keywords if kw.arg == FIELD] + by_position
            case ast.Compare(left=left, comparators=comparators):
                operands = [left, *comparators]
                if any(map(_is_error_type, operands)):
                    return [operand for operand in operands if not _is_error_type(operand)]
            case ast.arg(arg='error_type', annotation=annotation) if annotation is not None:
                return [annotation]
        return []

    def _strings(self, node: ast.expr, seen: set[str]) -> set[str]:
        """The strings *node* can evaluate to, as far as reading the code tells."""

        def strings(*parts: ast.expr) -> set[str]:
            return set().union(*(self._strings(part, seen) for part in parts))

        match node:
            case ast.Constant(value=str(text)):
                return {text}
            case ast.IfExp(body=body, orelse=orelse):
                return strings(body, orelse)
            case (
                ast.BoolOp(values=parts)
                | ast.Tuple(elts=parts)
                | ast.List(elts=parts)
                | ast.Set(elts=parts)
            ):
                return strings(*parts)
            case ast.Subscript(value=ast.Name(id='Literal'), slice=literal):
                return strings(literal)
            case ast.Call(func=ast.Attribute(attr='get'), args=[_, default]):
                return strings(default)
            case ast.Name(id=name) if name not in seen:
                seen.add(name)
                return strings(*self._bound(name, self.local.values, self.package.values))
            case ast.Call(func=ast.Name(id=name)) if name not in seen:
                seen.add(name)
                return strings(*self._bound(name, self.local.returns, self.package.returns))
        return set()

    def _bound(
        self,
        name: str,
        local: dict[str, list[ast.expr]],
        package: dict[str, list[ast.expr]],
    ) -> list[ast.expr]:
        """What *name* is bound to here, or in the package if this module imports it.

        A name bound nowhere here, such as a parameter, has no known value.
        """
        if name in local:
            return local[name]
        return package.get(name, []) if name in self.imported else []


def _called_name(func: ast.expr) -> str | None:
    """The name of the function a call calls: ``f(...)`` or ``obj.f(...)``."""
    match func:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def _is_field_name(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == FIELD


def _is_error_type(node: ast.expr) -> bool:
    """Whether *node* reads an error_type: ``error_type``, ``x.error_type``,
    ``x['error_type']`` or ``x.get('error_type')``."""
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name == FIELD
        case ast.Subscript(slice=key):
            return _is_field_name(key)
        case ast.Call(func=ast.Attribute(attr='get'), args=[key, *_]):
            return _is_field_name(key)
    return False
