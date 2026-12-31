"""Whether a verifier can change a list of its own, for ``deepgym check``.

There are many ways to do that: by a second name, in a function, through what holds the list. So
this follows it to every place where the verifier has it. At the places that are known here, such as
a comparison, a list stays as it is. Any other place counts as a change.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from typing import NamedTuple

from deepgym.factory.verifier_names import Names, names

_READ = frozenset(
    'abs all any bool copy.deepcopy float int isinstance json.dumps json.load json.loads len print '
    'range repr round str type'.split()
)
"""Functions that change nothing, and whose result holds nothing of the first thing that they are
given. What comes after it can be a hook of ``json.loads``."""
_TAKE_IN = frozenset(
    'copy.copy dict enumerate list max min reversed set sorted sum tuple zip'.split()
)
"""Functions that change nothing, and whose result holds what they are given, or a part of it. Those
of ``random`` do so too, except ``shuffle``."""
_MODULES = frozenset({'copy', 'json', 'random'})
_HOOKS = frozenset({'cls', 'default', 'key', None})
"""Arguments of these that can be a function, which then gets the parts. ``None`` stands for
``**more``."""
_READ_METHODS = frozenset({'count', 'index', 'split', 'splitlines', 'strip'})
_PART_METHODS = frozenset({'copy', 'get', 'items', 'keys', 'values'})
_FILL_METHODS = frozenset({'add', 'append', 'extend', 'insert', 'update'})


class _UnclearError(Exception):
    """A list is at a place that isn't known, so it can change there."""


class _Holder(NamedTuple):
    """A name that has the list."""

    name: str
    itself: bool = True
    """Whether it stands for the list or a part of it. If not, it has the list in it, and may get
    more things."""
    had_it: bool = True
    """Whether what it stands for may have more names than those that got it from here."""


def made_here(known: Names, *values: ast.expr) -> bool:
    """Whether *values* come only from what is written in the verifier, so that the answer neither
    gave nor chose any of it."""
    left, seen, own = [*values], set(), set()
    while left:
        for node in ast.walk(left.pop()):
            if not isinstance(node, ast.Name):
                continue
            if whole := known.known_as(node):
                if whole in _READ | _MODULES or _takes_in(whole):
                    continue
                return False
            binding, start = known.binding(node.id, node), known.start(node.id, node)
            if isinstance(start, ast.For) and not known.is_in(start, node):
                return False  # the answer can have ended the loop
            if binding not in seen:
                seen.add(binding)
                own.add(node.id)
                left += known.values(binding)
                if isinstance(binding, ast.FunctionDef):
                    left.append(binding)  # what it returns can hang on any part of it
    return never_changed(known, own)


def never_changed(known: Names, held: Iterable[str]) -> bool:
    """Whether nothing in the verifier can change what the names *held* stand for."""
    left, seen = [_Holder(name) for name in held], set()
    try:
        while left:
            if (one := left.pop()) not in seen:
                seen.add(one)
                left += _shared_with(known, one)
    except _UnclearError:
        return False
    return True


def _takes_in(whole: str) -> bool:
    return whole in _TAKE_IN or (whole.startswith('random.') and whole != 'random.shuffle')


def _shared_with(known: Names, one: _Holder) -> Iterator[_Holder]:
    """The names that have the same list as *one*, or a part of it."""
    if one.had_it:
        if one.name not in known.given:
            raise _UnclearError
        for value in known.given[one.name]:
            yield from (_Holder(name) for name in _made_of(known, value))
    for node in known.used.get(one.name, ()):
        if isinstance(node.ctx, ast.Load):
            yield from _goes_to(known, node, one.itself)
        elif isinstance(known.above[node], ast.AugAssign):
            raise _UnclearError


def _made_of(known: Names, value: ast.expr) -> Iterator[str]:
    """The names of what *value* gives, of its parts, and of what it is taken from."""
    parts: Iterable[ast.expr] = ()
    match value:
        case ast.Constant() | ast.JoinedStr() | ast.Compare() | ast.UnaryOp():
            pass
        case ast.Name(id=name):
            yield name
        case ast.List(elts=parts) | ast.Tuple(elts=parts) | ast.Set(elts=parts):
            pass
        case ast.Dict(values=parts) | ast.BoolOp(values=parts):
            pass
        case ast.IfExp(body=one, orelse=two) | ast.BinOp(left=one, right=two):
            parts = [one, two]
        case (
            ast.ListComp(elt=one)
            | ast.SetComp(elt=one)
            | ast.GeneratorExp(elt=one)
            | ast.DictComp(value=one)
            | ast.Starred(value=one)
            | ast.Subscript(value=one)
        ):
            parts = [one]
        case ast.Call(func=func, args=args, keywords=more):
            args = [*args, *(keyword.value for keyword in more)]
            match known.known_as(func), func:
                case whole, _ if whole in _READ:
                    parts = args[1:]
                case whole, _ if _takes_in(whole):
                    parts = args
                case '', ast.Name(id=name):
                    yield name  # what a function of the verifier returns
                case '', ast.Attribute(value=one):
                    parts = [one, *args]  # of a list, a dict or a text, as nothing else is known
                case _:
                    raise _UnclearError
        case _:
            raise _UnclearError
    for part in parts:
        yield from _made_of(known, part)


def _goes_to(known: Names, node: ast.AST, itself: bool) -> Iterator[_Holder]:
    """The names that get what *node* stands for, or a part of it, from where it is."""
    above = known.above[node]
    match above:
        case ast.Compare() | ast.FormattedValue() | ast.UnaryOp() | ast.Slice() | ast.Expr():
            pass
        case ast.If() | ast.While():
            pass
        case ast.Assert(test=test) if test is node:
            pass
        case ast.Subscript(slice=key) if key is node:
            pass
        case ast.Subscript(ctx=ast.Load()):
            yield from _goes_to(known, above, True)
        case ast.Starred() | ast.keyword() | ast.BoolOp() | ast.IfExp() | ast.BinOp():
            yield from _goes_to(known, above, itself)
        case ast.List() | ast.Tuple() | ast.Set() | ast.Dict():
            yield from _goes_to(known, above, itself)
        case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
            yield from _goes_to(known, above, itself)
        case ast.stmt() if isinstance(known.scope(above), ast.ClassDef):
            raise _UnclearError  # it is reached by Game.rows then
        case ast.For(target=target) | ast.comprehension(target=target):
            yield from (_Holder(name, had_it=False) for name in names(target))
        case ast.Assign(targets=[ast.Name(id=name)]) | ast.AnnAssign(target=ast.Name(id=name)):
            yield _Holder(name, itself, had_it=False)
        case ast.Return():
            function = known.scope(above)
            if function.decorator_list or isinstance(known.scope(function), ast.ClassDef):
                raise _UnclearError  # it isn't only called by its name
            yield _Holder(function.name, itself, had_it=False)
        case ast.Attribute(attr=attr) if (
            isinstance(call := known.above[above], ast.Call) and call.func is above
        ):
            if attr in _PART_METHODS:
                yield from _goes_to(known, call, True)
            elif attr not in _READ_METHODS and (itself or attr not in _FILL_METHODS):
                raise _UnclearError
        case ast.Call(func=func) if func is node:  # what a function of the verifier returned
            yield from _goes_to(known, above, itself)
        case ast.Call(func=func) if known.gets_copies(func):
            pass
        case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr=attr)) if (
            attr in _FILL_METHODS
        ):
            yield _Holder(name, itself=False)
        case ast.Call() if node in known.parameters:
            yield from (_Holder(name, itself, had_it=False) for name in known.parameters[node])
        case ast.Call(func=func, args=args, keywords=more) if _HOOKS.isdisjoint(
            keyword.arg for keyword in more
        ) and ((whole := known.known_as(func)) in _READ or _takes_in(whole)):
            if whole not in _READ or node not in args[:1]:
                yield from _goes_to(known, above, True)
        case _:
            raise _UnclearError
