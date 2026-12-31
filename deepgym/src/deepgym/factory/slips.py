"""Slips of a first gym that every check passes, as sentences for ``deepgym check``.

Each takes the score from a right answer, or gives it to a wrong one. They are warnings: none
changes a result, and no approval keeps them. Three are found by reading ``task.md`` and
``verifier.py``, so a verifier that is written in another way can hide them. For the fourth, a
reference without a function or class, which may be a plain text, is graded once more.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from deepgym.adversarial import loaded_names, public_names
from deepgym.factory.own_copy import compared_after_a_call
from deepgym.models import Environment
from deepgym.qa.report import QACheck
from deepgym.qa.single_turn import is_code
from deepgym.registry import load_environment_dir
from deepgym.verifier_template import parse_python

if TYPE_CHECKING:
    from deepgym.core import DeepGym
    from deepgym.qa.outage import QAClient


_Binding = tuple[set[str], ast.expr]
"""The names on the left of an assignment, and what they get."""


def slips(env_dir: Path, checks: Sequence[QACheck], dg: DeepGym | QAClient) -> list[str]:
    """What an author should look at in the gym at *env_dir*, each with its cure.

    Args:
        env_dir: The folder that *checks* are about.
        checks: What :func:`~deepgym.factory.check.check_env` said of it.
        dg: Client whose backend runs the verifier.
    """
    found: list[str] = []
    with suppress(Exception):  # no warning may end a check, and *checks* say what is wrong
        env = load_environment_dir(env_dir)
        if isinstance(env, Environment):
            tree = parse_python(env.verifier_source)
            looks = _unnamed(env), _first_round(tree), _own_copy(tree, checks)
            for said in (*looks, _line_end(env, checks, dg)):
                found.extend(said)
    return found


def _unnamed(env: Environment) -> Iterator[str]:
    """The task names nothing that the verifier calls. If it names one thing, the others may be
    names that the verifier takes too. A verifier that lists what the answer has takes any name."""
    if re.search(r'\b(dir|vars|getmembers|__dict__)\b', env.verifier_source):
        return
    called = public_names(loaded_names(env))
    words = re.findall(r'\w+', env.task.replace(r'\_', '_'))  # Markdown can have sort\_rows
    words += [word.strip('_') for word in words]  # or _sort_rows_
    if called and set(called).isdisjoint(words):
        yield (
            f'task.md: never names what verifier.py calls ({", ".join(called)}); a right answer '
            'can call it anything, so name it in the task'
        )


def _first_round(tree: ast.Module) -> Iterator[str]:
    """A loop over cases that returns in its first round, whatever it finds. One that calls nothing
    looks at no answer."""
    bound = list(_bindings(tree))
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.For) or not _are_cases(loop.iter, bound):
            continue
        inside = {type(node) for part in loop.body for node in ast.walk(part)}
        if _returns(loop.body) and ast.Call in inside and ast.Continue not in inside:
            yield (
                f'verifier.py:{loop.lineno}: this loop returns in its first round, so only the '
                'first case counts; put the return behind the loop'
            )


def _are_cases(value: ast.expr, bound: Sequence[_Binding]) -> bool:
    """Whether *value* is several cases that the verifier writes out, a name for them, or any name
    in capitals. Another loop can be there to find the first of something, or to try again."""
    match value:
        case ast.List(elts=items) | ast.Tuple(elts=items) | ast.Set(elts=items):
            return len(items) > 1
        case ast.Dict(values=items):
            return len(items) > 1
        case ast.Name(id=name):
            values = [value for names, value in bound if name in names]
            return name.isupper() or (bool(values) and all(_are_cases(v, ()) for v in values))
        case ast.Call(func=ast.Name(id='enumerate' | 'zip' | 'sorted'), args=[_, *_] as given):
            return all(_are_cases(each, bound) for each in given)
        case ast.Call(func=ast.Attribute(value=held, attr='items' | 'values'), args=[]):
            return _are_cases(held, bound)
    return False


def _returns(body: Sequence[ast.stmt]) -> bool:
    """Whether *body* ends with a return, whichever way it takes. A ``with`` doesn't count: it can
    go on behind an error."""
    match body[-1]:
        case ast.Return():
            return True
        case ast.If(body=then, orelse=[_, *_] as other):
            return _returns(then) and _returns(other)
        case ast.Try(body=inner, handlers=handlers, orelse=other):
            return all(map(_returns, [other or inner, *(handler.body for handler in handlers)]))
    return False


def _bindings(tree: ast.Module) -> Iterator[_Binding]:
    """Each binding in *tree*. What a loop goes over is an ``ast.Starred``."""
    for node in ast.walk(tree):
        match node:
            case ast.Assign(targets=targets, value=value):
                yield set().union(*map(_names, targets)), value
            case (
                ast.AnnAssign(target=target, value=ast.expr() as value)
                | ast.AugAssign(target=target, value=value)
            ):
                yield _names(target), value
            case (
                ast.For(target=target, iter=several)
                | ast.comprehension(target=target, iter=several)
            ):
                yield _names(target), ast.Starred(several)
            case ast.arg(arg=name):
                yield {name}, ast.Name(name)


def _names(node: ast.AST) -> set[str]:
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def _own_copy(tree: ast.Module, checks: Sequence[QACheck]) -> Iterator[str]:
    """The verifier compares its own list after the answer got a copy of it."""
    fails = any(check.name == 'reference_passes' and not check.passed for check in checks)
    for name, line in compared_after_a_call(tree, in_place=fails):
        yield (
            f"verifier.py:{line}: {name} is the verifier's own, and the answer got a copy, so this "
            'never shows what the answer did to it; let a driver beside the answer (load_files) '
            'return it, and compare that'
        )


def _line_end(env: Environment, checks: Sequence[QACheck], dg: DeepGym | QAClient) -> Iterator[str]:
    """The reference scores otherwise with a line end more or less. To a function or class it means
    nothing, and a diff is no text to compare, so only another answer is graded for it, and only
    where the score is steady."""
    judged = {check.name: check for check in checks}
    steady, text = judged.get('deterministic'), env.reference_solution
    if steady is None or not steady.passed or not text or is_code(text):
        return
    if env.reference_solution_path and env.reference_solution_path.suffix == '.diff':
        return
    bare = text.rstrip('\r\n')
    how, changed = ('without its last', bare) if bare != text else ('with a', f'{text}\n')
    (other,) = dg.run_batch(env, [changed]).results
    first = judged['reference_passes'].graded['reference']
    before, after = f'{first.score:g}', f'{other.score:g}'
    if other.has_verdict and before != after:
        yield (
            f'verifier.py: the reference scores {before}, but {how} line end {after}; an answer '
            'can end either way, so compare after strip(), unless the task says how it ends'
        )
