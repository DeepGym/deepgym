"""A verifier that looks at its own list for what the answer did to it, for ``deepgym check``.

The answer runs in a process of its own and gets a copy of each argument. So after
``before = list(rows)`` the two are the same whatever the answer did, unless the verifier itself
changes one of them, or gives its name to something else.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from contextlib import suppress

from deepgym.factory.list_changes import made_here, never_changed
from deepgym.factory.verifier_names import RUNS_LATER, Names, names, root

_READINGS = frozenset({'json.dumps', 'len', 'repr', 'sorted', 'str', 'tuple'})
"""Functions that say the same of a list as long as it stays the same."""


def compared_after_a_call(tree: ast.Module, *, in_place: bool) -> Iterator[tuple[str, int]]:
    """What the verifier in *tree* gives to the answer and then compares: its name, and the line.

    Args:
        tree: The verifier.
        in_place: Whether to name a comparison with what the answer should have made of the list,
            too. No answer can meet that, so where the reference passes it means something else.
    """
    with suppress(RecursionError):  # where the code nests too deep to be followed, nothing is said
        known = Names(tree)
        if known.unseen:
            return
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and root(n) in known.asked]
        found: dict[int, str] = {}
        for node in ast.walk(tree):
            match node:
                case ast.Compare(left=left, ops=[ast.Eq() | ast.NotEq()], comparators=[right]):
                    if known.is_fixed(left) or known.is_fixed(right):
                        continue
                    for shown, other in ((left, right), (right, left)):
                        name = _never_differs(known, calls, node, shown, other)
                        if in_place and not name and _has_to_hold(known, node, node.ops[0]):
                            name = _filled_by_the_answer(known, calls, node, shown, other)
                        if name:
                            found.setdefault(node.lineno, name)
        yield from ((name, line) for line, name in sorted(found.items()))


def _never_differs(
    known: Names, calls: list[ast.Call], compared: ast.Compare, shown: ast.expr, other: ast.expr
) -> str:
    """Which of the two the answer got, if one was made from the other and nothing changes them."""
    rows, kept, besides = shown, other, []
    start = known.start(root(other if isinstance(other, ast.Name) else shown), compared)
    value = getattr(start, 'value', None)
    if not isinstance(other, ast.Name):
        if not isinstance(other, ast.List | ast.Dict | ast.Set) or not _same(value, other):
            return ''
    elif _same(value, shown) and isinstance(value, ast.Call) and value.args:
        # the same reading of it, such as json.dumps(rows, indent=2)
        rows, *besides = [*value.args, *(keyword.value for keyword in value.keywords)]
        if known.known_as(value.func) not in _READINGS or known.is_fixed(rows):
            return ''
    elif not _same(known.copied(value), shown):
        return ''
    between = [call for call in calls if _place(start) < _place(call) < _place(compared)]
    with_rows = any(_takes(call, rows) for call in between)
    with_kept = any(_takes(call, kept) for call in between)
    if with_rows == with_kept or not _stay(known, compared, start, rows, kept, *besides):
        return ''
    return ast.unparse(rows if with_rows else kept)


def _filled_by_the_answer(
    known: Names, calls: list[ast.Call], compared: ast.Compare, rows: ast.expr, want: ast.expr
) -> str:
    """The name of *rows*, if it should be *want* after a call whose result nobody takes."""
    start = known.start(root(rows), compared)
    if start is None or _same(getattr(start, 'value', None), want):  # it is what it was before
        return ''
    given = [c for c in calls if _place(start) < _place(c) < _place(compared) and _takes(c, rows)]
    unused = all(isinstance(known.above[call], ast.Expr) for call in given)
    return ast.unparse(rows) if given and unused and made_here(known, rows, want) else ''


def _has_to_hold(known: Names, part: ast.expr, op: ast.cmpop) -> bool:
    """Whether the full score hangs on *part*, which else may only pick what comes next."""
    above = known.above[part]
    match op, above:
        case (
            (ast.Eq(), ast.BoolOp(op=ast.And()))
            | (ast.NotEq(), ast.BoolOp(op=ast.Or()))
            | (ast.Eq(), ast.Call(func=ast.Name(id='bool' | 'float')))
            | (ast.Eq(), ast.IfExp(orelse=ast.Constant(0)))
        ):
            return _has_to_hold(known, above, op)
        case (ast.Eq(), ast.Assert()) | (ast.NotEq(), ast.If(body=[ast.Raise(), *_])):
            return True
        case ast.Eq(), ast.Dict(keys=keys, values=values):
            return any(
                value is part and getattr(key, 'value', None) == 'passed'
                for key, value in zip(keys, values, strict=True)
            )
        case (ast.Eq(), ast.Return()) | (
            ast.NotEq(),
            ast.If(body=[ast.Return(ast.Constant(0)), *_]),
        ):
            return getattr(known.scope(above), 'name', 'verify') == 'verify'
    return False


def _stay(known: Names, compared: ast.Compare, start: ast.stmt, *ones: ast.expr) -> bool:
    """Whether all of *ones* are, where they are *compared*, what they were after *start*."""
    held = names(*ones)
    return (
        all(_is_steady(one) for one in ones)
        and all(_is_the_same(known, name, compared, start) for name in held)
        and _follows(known, compared, start)
        and never_changed(known, held)
    )


def _is_the_same(known: Names, name: str, compared: ast.Compare, start: ast.stmt) -> bool:
    """Whether *name* has one value from *start* on, or from before it."""
    binding = known.binding(name, compared)
    if binding is None or binding is not known.binding(name, start):
        return False
    # a loop around the function can go on while that waits
    return not known.takes_turns or known.scope(binding) is known.scope(start)


def _follows(known: Names, node: ast.AST, start: ast.stmt) -> bool:
    """Whether *node*, which stands further down than *start*, never runs without it."""
    later = False  # what a loop defines can run in another round
    while (above := known.above.get(node)) is not None:
        if isinstance(node, RUNS_LATER):
            later = True
        for block in (getattr(above, part, None) for part in ('body', 'orelse', 'finalbody')):
            if isinstance(block, list) and start in block and node in block:
                return not later or isinstance(above, ast.Module | ast.FunctionDef)
        node = above
    return False


def _takes(call: ast.Call, rows: ast.expr) -> bool:
    """Whether *rows* is an argument of *call*, or in one that is written out."""
    given = [*call.args, *(keyword.value for keyword in call.keywords)]
    for one in given:  # which grows
        if _same(one, rows):
            return True
        if isinstance(one, ast.Starred | ast.Tuple | ast.Dict | ast.List):
            given += ast.iter_child_nodes(one)
    return False


def _is_steady(node: ast.expr) -> bool:
    """Whether *node* gives the same for as long as its names do."""
    return not any(isinstance(part, ast.Call) for part in ast.walk(node))


def _same(one: ast.AST | None, other: ast.expr) -> bool:
    return one is not None and ast.unparse(one) == ast.unparse(other)


def _place(node: ast.expr | ast.stmt) -> tuple[int, int]:
    return node.lineno, node.col_offset
