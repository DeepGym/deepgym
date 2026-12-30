"""Whether a verifier's source shows that no solution can get a result from it.

A function or a body that ends without a result may do so because of the solution, as in
``if ok: return 1.0``, so that is the solution's judged 0. But one that has no way to a result
gave none to a right solution either, and its 0 would say nothing: then there is no verdict.
The source alone decides that, before the solution runs. In doubt the 0 stays.
"""

from __future__ import annotations

import ast
import functools
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import PurePosixPath

from deepgym.models import VerifierMode
from deepgym.verifier_lint import RISKY_MODULES, imported_modules
from deepgym.verifier_template import (
    NOT_PYTHON,
    VERIFIERS_KEPT,
    parse_python,
    verifier_mode_of,
)

_EXITING = frozenset({'argparse', 'optparse'})
"""Modules that end the program for their caller. ``unittest`` does too, and is a risky one."""

_HARMLESS = (sys.stdlib_module_names | {'deepgym_solution'}) - RISKY_MODULES - _EXITING
"""Modules that neither end the program nor run a text or a file that may."""

_OWN_WAY = re.compile(
    r'\b_?exit\b|\bquit\b|SystemExit|\bexec(?!ut)|\beval\b|__import__'
    r'|\bdup2?\b|redirect_stdout|setattr'
)
"""Words of a verifier whose own printed verdict can count: it ends by itself, puts another program
in its place (``os.execv``), runs a text, or sends what DeepGym prints after it elsewhere
(``os.dup2``, ``setattr(sys, 'stdout', ...)``). ``sys.executable`` is none of them."""


def gives_no_result(source: str, mode: VerifierMode, files: Iterable[str]) -> bool:
    """Whether no solution can get a result from the verifier *source*, which runs beside the
    gym's own *files*."""
    imported = _imported_without_a_way(source, mode)
    # A file of the gym can stand in for a module of the standard library.
    return imported is not None and imported.isdisjoint(
        PurePosixPath(file).parts[0].partition('.')[0] for file in files
    )


# One parse per verifier, not per answer; an eviction only re-parses and changes no result.
@functools.lru_cache(maxsize=VERIFIERS_KEPT)
def _imported_without_a_way(source: str, mode: VerifierMode) -> frozenset[str] | None:
    """The modules that the verifier *source* imports, or None if it may have a way to a result,
    be it in one of them."""
    if _OWN_WAY.search(source):
        return None
    try:
        tree = parse_python(source)
    except NOT_PYTHON:
        return None
    shape = verifier_mode_of(tree) if mode == 'auto' else mode
    if shape == 'script':  # It gives its result by printing it.
        return None
    judge = tree if shape == 'body' else _verify_in(tree)
    if judge is None or any(found.value for found in own_returns(judge)):
        return None
    if _given('print', tree) or _sets(('stdout', 'excepthook'), tree):
        return None
    imported = frozenset(imported_modules(tree))
    return imported if imported <= _HARMLESS else None


def _verify_in(tree: ast.Module) -> ast.FunctionDef | None:
    """The function ``verify`` of *tree*, unless a decorator or anything else replaces it."""
    match _given('verify', tree):
        case [ast.FunctionDef(decorator_list=[]) as verify]:
            return verify
    return None


def _given(name: str, tree: ast.Module) -> list[ast.AST]:
    """What in *tree* can give *name* a meaning: a definition, an import, ``name = ...``,
    ``module.name = ...``, or the name as a text, as in ``globals()['name'] = ...``."""
    return [
        node
        for node in ast.walk(tree)
        if any(isinstance(value, str) and value == name for _, value in ast.iter_fields(node))
        and not isinstance(getattr(node, 'ctx', None), ast.Load)
    ]


def _sets(names: Iterable[str], tree: ast.Module) -> bool:
    """Whether *tree* sets one of *names* in a module, as in ``sys.stdout = sys.stderr``. A plain
    ``stdout = ...`` is the verifier's own variable."""
    return any(isinstance(node, ast.Attribute) for name in names for node in _given(name, tree))


def own_returns(
    function: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterator[ast.Return]:
    """Return statements of *function* itself, not of functions nested in it. The body of a
    verifier parses as a module."""
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Return):
            yield node
        if not isinstance(node, nested):
            stack.extend(ast.iter_child_nodes(node))
