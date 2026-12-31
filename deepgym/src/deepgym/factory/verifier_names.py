"""What the names in a verifier stand for, for ``deepgym check``.

Two functions that both have a ``rows`` are looked at as one, except by :meth:`Names.binding`. What
gets its value in a way that isn't known here can stand for anything.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator

_ANYTHING = ast.Name('*')
"""Stands for what isn't seen, such as what a caller elsewhere gives to a function."""
RUNS_LATER = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda | ast.GeneratorExp
_SCOPE = RUNS_LATER | ast.ListComp | ast.SetComp | ast.DictComp | ast.ClassDef | ast.Module
_MAKERS = {
    'deepgym_solution.load_files': 'deepgym_solution',
    'deepgym_solution.load_solution': 'deepgym_solution',
    'random.Random': 'random',
}
"""Functions whose result has functions as a module has, such as ``rng.choice``."""
_UNSEEN = frozenset({'*', 'eval', 'exec', 'globals', 'locals', 'setattr', 'vars'})
"""Where a verifier has one of these, a name can get its value unseen. ``*`` is what is imported."""
_OF_CONTAINERS = frozenset(name for kind in (dict, list, set) for name in dir(kind))


class Names:
    """The names of a verifier."""

    def __init__(self, tree: ast.Module) -> None:
        nodes = list(ast.walk(tree))
        self.above = {below: node for node in nodes for below in ast.iter_child_nodes(node)}
        self.takes_turns = any(isinstance(n, ast.Yield | ast.YieldFrom | ast.Await) for n in nodes)
        """Whether a function can stop, and go on after others did something."""
        self.used: dict[str, list[ast.Name]] = {}
        self._bound: dict[str, list[ast.AST]] = {}
        for node in nodes:
            if isinstance(node, ast.Name):
                self.used.setdefault(node.id, []).append(node)
            for name in _binds(node):
                self._bound.setdefault(name, []).append(node)
        self.unseen = not _UNSEEN.isdisjoint([*self.used, *self._bound])
        """Whether nothing is sure here."""
        self.parameters: dict[ast.AST, list[str]] = {}
        """The parameters that get an argument of a call."""
        self._passed: dict[ast.AST, list[ast.expr]] = {}
        for node in nodes:
            if isinstance(node, ast.FunctionDef):
                self._pass_on(node)
        self.given = {
            name: [value for node in by for value in self.values(node)]
            for name, by in self._bound.items()
        }
        """What each name is given, and what each function returns. What a name is given a part of,
        as in a loop, is an ``ast.Starred``."""
        self._own = {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
        self._set = {
            n.attr for n in nodes if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
        }
        self._whole = dict(self._imports())
        self._whole |= dict(self._made())
        self._answer = self._from_the_answer(self._is_answer, besides=self._own)
        self.asked = self._from_the_answer(lambda value, found: root(value) in found)
        """The names of the answer, of its parts and of what it gave, and the functions of the
        verifier that return such a thing."""

    def known_as(self, func: ast.expr) -> str:
        """The whole name of a function that isn't the verifier's own, as ``copy.deepcopy``."""
        match func:
            case ast.Name(id=name):
                return self._whole.get(name, '' if name in self._bound else name)
            case ast.Attribute(value=ast.Name(id=name), attr=attr) if name in self._whole:
                return f'{self._whole[name]}.{attr}'
        return ''

    def gets_copies(self, func: ast.expr) -> bool:
        """Whether *func* is surely a function of the answer.

        What the answer gave can be a plain list or dict. That is the verifier's own from then on:
        it keeps what ``append`` is given, and can have a function of the verifier in it."""
        return self._is_answer(func, self._answer)

    def copied(self, value: ast.expr | None) -> ast.expr | None:
        """What *value* is a copy of, such as ``rows`` for ``list(rows)``, ``rows[:]``,
        ``rows.copy()`` or ``[row[:] for row in rows]``."""
        match value:
            case ast.Call(args=[rows], keywords=[]):
                copies = {'copy.copy', 'copy.deepcopy', 'dict', 'list', 'set'}
                return rows if self.known_as(value.func) in copies else None
            case ast.Call(func=ast.Attribute(value=rows, attr='copy'), args=[]):
                return rows
            case ast.Subscript(value=rows, slice=ast.Slice(lower=None, upper=None, step=None)):
                return rows
            case ast.ListComp(
                elt=part,
                generators=[ast.comprehension(target=ast.Name(id=name), iter=rows, ifs=[])],
            ):
                part = self.copied(part) or part
                return rows if isinstance(part, ast.Name) and part.id == name else None
        return None

    def is_fixed(self, value: ast.expr) -> bool:
        """Whether *value* is a text, a number or a tuple of those, which no answer can change."""
        left, seen = [value], set()
        for one in left:  # which grows
            match one:
                case ast.Constant() | ast.JoinedStr():
                    pass
                case ast.Tuple(elts=parts):
                    left += parts
                case ast.UnaryOp(operand=part):
                    left.append(part)
                case ast.Name(id=name) if name in self.given:
                    left += [] if name in seen else self.given[name]
                    seen.add(name)
                case _:
                    return False
        return True

    def binding(self, name: str, at: ast.AST) -> ast.AST | None:
        """What gives *name* the value that it has where *at* is, if only one thing does."""
        while (at := self.above.get(at)) is not None:
            if found := [n for n in self._bound.get(name, ()) if self.scope(n) is at]:
                return found[0] if len(found) == 1 else None
        return None

    def scope(self, node: ast.AST) -> ast.AST:
        """The function, class, comprehension or module that *node* is in."""
        while not isinstance(node := self.above[node], _SCOPE):
            pass
        return node

    def is_in(self, outer: ast.AST, node: ast.AST | None) -> bool:
        """Whether *node* is a part of *outer*."""
        while node is not None and node is not outer:
            node = self.above.get(node)
        return node is outer

    def start(self, name: str, at: ast.AST) -> ast.stmt | None:
        """The statement that :meth:`binding` is in."""
        node = self.binding(name, at)
        while node is not None and not isinstance(node, ast.stmt):
            node = self.above[node]
        return node

    def _from_the_answer(
        self, gives: Callable[[ast.expr, set[str]], bool], besides: set[str] = frozenset()
    ) -> set[str]:
        """The names that are only given what *gives* takes for the answer's."""
        found = {name for name in self._whole if self._whole[name].startswith('deepgym_solution')}
        while more := {
            name
            for name, values in self.given.items()
            if name not in found | besides and all(gives(value, found | {name}) for value in values)
        }:
            found |= more
        return found

    def _is_answer(self, node: ast.expr, found: set[str]) -> bool:
        """Whether *node* begins with one of *found*, and takes nothing out of a list or dict."""
        while not isinstance(node, ast.Name):
            part = ''
            match node:
                case ast.Attribute(value=held, attr=part):
                    pass
                case ast.Call(func=ast.Name(id='getattr'), args=[held, ast.Constant(value=part)]):
                    pass
                case ast.Call(func=held):
                    pass
                case _:
                    return False
            may_be_data = part in _OF_CONTAINERS and self.known_as(held) != 'deepgym_solution'
            if may_be_data or part in self._set:
                return False
            node = held
        return node.id in found

    def _imports(self) -> Iterator[tuple[str, str]]:
        """The names that only ever stand for one thing from a module, and what that is."""
        for name, by in self._bound.items():
            wholes = {self._whole_name(node) if isinstance(node, ast.alias) else '' for node in by}
            if len(wholes) == 1 and (whole := wholes.pop()):
                yield name, whole

    def _whole_name(self, node: ast.alias) -> str:
        match self.above[node]:
            case ast.ImportFrom(module=module):
                return f'{module}.{node.name}'
        return node.name if node.asname else node.name.split('.')[0]

    def _made(self) -> Iterator[tuple[str, str]]:
        """The names that only ever stand for what one of ``_MAKERS`` made."""
        for name in self.given.keys() - self._own:
            values = [value for value in self.given[name] if ast.unparse(value) != name]
            makers = {self.known_as(v.func) if isinstance(v, ast.Call) else '' for v in values}
            wholes = {_MAKERS.get(maker) for maker in makers}
            if len(wholes) == 1 and (whole := wholes.pop()):
                yield name, whole

    def values(self, node: ast.AST | None) -> list[ast.expr]:
        """What the name that *node* binds gets there, or a part of."""
        match node:
            case ast.Name():
                return [self._assigned(node)]
            case ast.arg():
                return self._passed.get(node, [_ANYTHING])
            case ast.FunctionDef(decorator_list=[]):
                inside = list(ast.walk(node))
                if not any(isinstance(n, ast.Yield | ast.YieldFrom) for n in inside):
                    returned = [n.value for n in inside if isinstance(n, ast.Return) and n.value]
                    return returned or [_ANYTHING]
        return [_ANYTHING]

    def _assigned(self, node: ast.expr) -> ast.expr:
        above = self.above[node]
        while isinstance(above, ast.Tuple):
            above = self.above[above]
        match above:
            case ast.Assign(targets=[target], value=value):
                return value if target is node else ast.Starred(value)
            case ast.AnnAssign(value=ast.expr() as value):
                return value
            case ast.For(iter=value) | ast.comprehension(iter=value):
                return ast.Starred(value)
        return _ANYTHING

    def _pass_on(self, function: ast.FunctionDef) -> None:
        """Note what the parameters of *function* are given, if all its calls are seen."""
        if any(not isinstance(node, ast.FunctionDef) for node in self._bound[function.name]):
            return
        taken, spoken_of = function.args, self.used.get(function.name, [])
        calls = [c for n in spoken_of if isinstance(c := self.above[n], ast.Call) and c.func is n]
        arguments = [arg for call in calls for arg in [*call.args, *call.keywords]]
        spread = any(isinstance(a, ast.Starred) or not getattr(a, 'arg', a) for a in arguments)
        method = isinstance(self.above[function], ast.ClassDef)
        if len(calls) != len(spoken_of) or spread or method:
            return
        if function.decorator_list:
            return
        by_place = [*taken.posonlyargs, *taken.args]
        by_name = {parameter.arg: parameter for parameter in [*by_place, *taken.kwonlyargs]}
        defaults = [*zip(reversed(by_place), reversed(taken.defaults))]
        for parameter, value in [*defaults, *zip(taken.kwonlyargs, taken.kw_defaults)]:
            if value:
                self._passed.setdefault(parameter, []).append(value)
        for call in calls:
            named = [(by_name[k.arg], k) for k in call.keywords if k.arg in by_name]
            for parameter, one in [*zip(by_place, call.args), *named]:
                value = one.value if isinstance(one, ast.keyword) else one
                self._passed.setdefault(parameter, []).append(value)
                self.parameters.setdefault(one, []).append(parameter.arg)


def root(node: ast.expr) -> str:
    """The name that ``rows.sort``, ``rows[0]``, ``answer.Cart().add`` or ``getattr(answer, 'add')``
    begins with, or nothing."""
    while True:
        match node:
            case ast.Call(func=ast.Name(id='getattr'), args=[held, *_]) | ast.Call(func=held):
                node = held
            case ast.Attribute(value=held) | ast.Subscript(value=held) | ast.Starred(value=held):
                node = held
            case _:
                return node.id if isinstance(node, ast.Name) else ''


def names(*nodes: ast.AST) -> set[str]:
    return {n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)}


def _binds(node: ast.AST) -> list[str]:
    """The names that *node* itself binds, or says to be bound elsewhere."""
    match node:
        case ast.Name(id=name, ctx=ast.Store()) | ast.arg(arg=name):
            return [name]
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            return [name]
        case ast.ExceptHandler(name=str(name)) | ast.MatchMapping(rest=str(name)):
            return [name]
        case ast.MatchAs(name=str(name)) | ast.MatchStar(name=str(name)):
            return [name]
        case ast.alias(name=name, asname=other):
            return [other or name.split('.')[0]]
        case ast.Global(names=several) | ast.Nonlocal(names=several):
            return several
    return []
