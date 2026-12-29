"""Mutation testing: small edits of the reference that a sound verifier must fail.

Each mutant changes one thing in the reference's syntax tree (stdlib ``ast``):

* off-by-one: an integer constant +1 or -1, or a comparison boundary (``<`` and ``<=``)
* constant return: a computed return value replaced by a constant of the same kind
* literal containers: swap two values, or move a unit between two numeric values
* swapped branch: an if/else (or ``a if c else b``) swapped, or a lone if negated
* dropped statement: one statement removed

A mutant survives when the verifier passes it or gives it full marks. Survivors
point at behavior the verifier never checks; the mutation score is the share of
judged mutants killed. Some mutants behave exactly like the reference (a redundant
guard dropped, say); mark each such mutant equivalent by its id (see
:mod:`deepgym.qa.equivalent`), or mark a whole line ``# pragma: no mutate`` to leave it alone.

Nothing here executes a mutant: each runs like a model solution, through
``DeepGym.run_batch``. On a local backend every judge run is confined (see
:func:`~deepgym.judge.local_judge`): the whole run sits in a sandbox-exec (macOS) or
bwrap (Linux) sandbox, so a mutant stays contained even if the verifier runs it
in-process, and everything the run started is taken down with it: by bwrap's PID
namespace, or on macOS by a kill that reaches only that sandbox. The price: sandboxes
don't nest, so inside the run a mutant isn't kept from the judge's files, which is
fine for edits of your own reference. Where neither sandbox works, the check is
inconclusive and nothing runs.
Sandbox providers run each judge in a disposable sandbox; mutants run only on those
that keep the whole sandbox offline (docker, modal, e2b), since apple and daytona
leave the judge online.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from decimal import Decimal
from itertools import combinations, takewhile
from operator import eq

from pydantic import BaseModel, ConfigDict

from deepgym.bwrap_help import way_out
from deepgym.core import DeepGym
from deepgym.judge import judges_at_once, local_isolation_kind
from deepgym.models import Environment, RunResult
from deepgym.qa.artifact_edits import Member, applied, trade
from deepgym.qa.baselines import graded_difference
from deepgym.qa.checks import _summary, case_score_check, solved
from deepgym.qa.equivalent import EQUIVALENT_FILE, HOW_TO_MARK, equivalent_marks, mark_notes
from deepgym.qa.evidence import as_evidence, error_names
from deepgym.qa.report import MUTANTS_CHECK, QACheck
from deepgym.sandboxes import PROVIDERS, sandbox_class
from deepgym.verifier_template import is_main_guard

MAX_MUTANTS = 100
"""Above this, an evenly spaced sample runs, so a long reference stays quick to check."""

MUTATION_WORKERS = 4
"""Mutants run four at a time: every run starts a judge and solution processes."""

OUT_OF_REACH = (
    'the verifier may depend on something the run cannot reach (writes outside its temp '
    'directory, the network, new processes on macOS), so mutants of it cannot be judged'
)
"""Why the reference may fail as the mutants' control and pass ordinary grading."""

_BOUNDARY: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
}
_SYMBOL = {
    ast.Lt: '<',
    ast.LtE: '<=',
    ast.Gt: '>',
    ast.GtE: '>=',
    ast.Eq: '==',
    ast.NotEq: '!=',
    ast.Add: '+',
    ast.Sub: '-',
    ast.Mult: '*',
    ast.Div: '/',
    ast.FloorDiv: '//',
    ast.Mod: '%',
}
_ARITHMETIC = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Add,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Mod,
    ast.Mod: ast.FloorDiv,
}
_EMPTY = {
    'list': '[]',
    'sorted': '[]',
    'dict': '{}',
    'set': 'set()',
    'frozenset': 'frozenset()',
    'tuple': '()',
    'str': "''",
    'bytes': "b''",
    'int': '0',
    'len': '0',
    'sum': '0',
    'float': '0.0',
}
"""A constant of each kind a return value can have, by type or builtin name."""
_KEPT = (
    ast.Pass,
    ast.Import,
    ast.ImportFrom,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Global,
    ast.Nonlocal,
)
"""Statements never dropped: removing them only breaks names, which proves nothing."""
_PRAGMA = '# pragma: no mutate'
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_UNIT_EACH_WAY = (Decimal(1), Decimal(-1))


class _Source:
    """Locate AST spans in the original bytes. Python's AST columns are UTF-8 offsets."""

    def __init__(self, source: str) -> None:
        self.text = source
        self.data = source.encode()
        self.lines = [0, *(m.end() for m in re.finditer(rb'\r\n?|\n', self.data))]

    def span(self, node: ast.expr | ast.stmt) -> tuple[int, int]:
        assert node.end_lineno is not None and node.end_col_offset is not None
        return (
            self.lines[node.lineno - 1] + node.col_offset,
            self.lines[node.end_lineno - 1] + node.end_col_offset,
        )

    def replace(self, node: ast.expr | ast.stmt, replacement: str) -> str:
        start, end = self.span(node)
        before, after = self.data[:start].decode(), self.data[end:].decode()
        # Keep compact syntax such as return{x} from becoming the identifier returnNone.
        if before and (before[-1] + replacement[0]).isidentifier():
            replacement = ' ' + replacement
        if after and (replacement[-1] + after[0]).isidentifier():
            replacement += ' '
        return before + replacement + after

    def member(self, label: str, node: ast.expr, value: object) -> Member:
        """The literal *node* as the shared edits take it, its place counted in characters."""
        start, end = (len(self.data[:offset].decode()) for offset in self.span(node))
        return Member(label, label, start, start, end, value)

    def return_input(self, first: ast.stmt, arg: str) -> str:
        if isinstance(first, ast.Return) and first.value is not None:
            return self.replace(first.value, arg)
        start, _ = self.span(first)
        line = first.lineno
        decorators = getattr(first, 'decorator_list', ())
        if decorators:
            line = decorators[0].lineno
            start = self.lines[line - 1] + first.col_offset
        indent = self.data[self.lines[line - 1] : start]
        newline = re.search(rb'\r\n?|\n', self.data[start:])
        separator = b'; ' if indent.strip() else (newline[0] if newline else b'\n') + indent
        return (
            self.data[:start] + f'return {arg}'.encode() + separator + self.data[start:]
        ).decode()

    def operator(self, left: ast.expr, right: ast.expr, old: str, new: str) -> str:
        start, end = self.span(left)[1], self.span(right)[0]
        # Between operands the only matching token outside a comment is the operator.
        gap = re.sub(
            rb'#[^\r\n]*|' + re.escape(old.encode()),
            lambda m: new.encode() if m[0] == old.encode() else m[0],
            self.data[start:end],
        )
        return (self.data[:start] + gap + self.data[end:]).decode()


def mutant_id(reference: str, source: str) -> str:
    """A mutant's name in equivalent_mutants.json: 12 hex digits of a SHA-256 over the
    SHA-256 of *reference* and the mutant's *source*. Any edit of the reference renames
    every mutant, even one that drops the edited text and so keeps its code."""
    digest = hashlib.sha256(hashlib.sha256(reference.encode()).digest() + source.encode())
    return digest.hexdigest()[:12]


class Mutant(BaseModel):
    """One mutated copy of the reference."""

    model_config = ConfigDict(frozen=True)

    line: int
    description: str
    """Where and what changed, e.g. 'line 7: off-by-one 1 -> 2'. Two edits of one line that
    read alike are named by the line and column where each first differs from the
    reference, e.g. 'line 4 column 20: off-by-one 1 -> 0'."""
    source: str
    id: str
    """Its name in equivalent_mutants.json, from :func:`mutant_id`."""

    @property
    def label(self) -> str:
        """How a report names it: its description and its id, e.g. 'line 7: off-by-one
        1 -> 2 [3f9a1c2b7d4e]'."""
        return f'{self.description} [{self.id}]'


def _short(node: ast.AST) -> str:
    return ast.unparse(node)


def _position(reference: str, edited: str) -> str:
    """Where *edited* first differs from *reference*: 'line L column C', counted from 1."""
    at = sum(takewhile(bool, map(eq, reference, edited)))
    breaks = [found.end() for found in re.finditer(r'\r\n?|\n', reference[:at])]
    return f'line {len(breaks) + 1} column {at - (breaks[-1] if breaks else 0) + 1}'


def _kind(node: ast.expr | None) -> str | None:
    """The kind of value an annotation or expression gives: 'list', 'int', 'bool', ..."""
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            key = name.lower()
        case ast.Subscript(value=base) | ast.Call(func=base):
            return _kind(base)
        case ast.List() | ast.ListComp():
            key = 'list'
        case ast.Dict() | ast.DictComp():
            key = 'dict'
        case ast.Set() | ast.SetComp():
            key = 'set'
        case ast.Tuple():
            key = 'tuple'
        case ast.JoinedStr():
            key = 'str'
        case ast.Compare() | ast.BoolOp() | ast.UnaryOp(op=ast.Not()):
            key = 'bool'
        case _:
            return None
    return key if key in _EMPTY or key == 'bool' else None


def _constants(value: ast.expr, annotation: ast.expr | None) -> list[str]:
    """Constants a return of *value* could be replaced by, guided by the return annotation."""
    kind = _kind(annotation) or _kind(value)
    if kind == 'bool':
        return ['True', 'False']
    return [_EMPTY[kind]] if kind else ['None']


def _returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[ast.Return]:
    """Return statements of *function* itself, not of functions nested in it."""
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Return):
            yield node
        if not isinstance(node, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


def _container_edits(
    source: _Source, node: ast.Dict | ast.List, pragma_lines: set[int]
) -> Iterator[tuple[int, str, str]]:
    """Trade each pair of literal values, keeping keys, element count and untouched bytes.

    The pair swaps, and two numbers pass a unit each way, as the values of a data file do.
    """
    # ponytail: a number passes a unit only if it is written in decimal digits. One in hex,
    # octal or binary, a complex one and a negative with a space or brackets after its sign
    # swap and no more: read them as Python does to add.
    if isinstance(node, ast.Dict):
        kind = 'dict'
        values = [v for k, v in zip(node.keys, node.values, strict=True) if k is not None]
    else:
        kind = 'list'
        values = node.elts
    entries = []
    for index, expr in enumerate(values, 1):
        if any(expr.lineno <= line <= (expr.end_lineno or expr.lineno) for line in pragma_lines):
            continue
        with contextlib.suppress(ValueError, TypeError):
            value = ast.literal_eval(expr)
            entries.append((expr.lineno, source.member(str(index), expr, value)))

    for (line, left), (_, right) in combinations(entries, 2):
        # A trade is named by its two labels: "swap dict values 1 and 2".
        named = replace(left, label=f'{kind} values {left.label}')
        for change in trade(source.text, named, right, swap=True, amounts=_UNIT_EACH_WAY):
            yield line, change.what, applied(source.text, change)


def _edits(
    source: _Source,
    node: ast.AST,
    annotation: ast.expr | None,
    *,
    implementation: bool = False,
    sequence_arg: str | None = None,
) -> Iterator[tuple[int, str, str]]:
    """Every single-step mutation of *node*, as (line, what changed, edited source)."""
    line = getattr(node, 'lineno', 0)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        for value in (node.value + 1, node.value - 1):
            yield line, f'off-by-one {node.value} -> {value}', source.replace(node, str(value))
    elif isinstance(node, ast.Constant) and type(node.value) is bool:
        yield (
            line,
            f'constant {node.value} -> {not node.value}',
            source.replace(node, str(not node.value)),
        )
    elif implementation and isinstance(node, ast.Constant) and type(node.value) is float:
        value = 0.0 if node.value else 1.0
        yield line, f'constant {node.value} -> {value}', source.replace(node, str(value))
    elif implementation and isinstance(node, (ast.BinOp, ast.AugAssign)):
        if replacement := _ARITHMETIC.get(type(node.op)):
            what = f'{type(node.op).__name__} -> {replacement.__name__}'
            left = node.target if isinstance(node, ast.AugAssign) else node.left
            right = node.value if isinstance(node, ast.AugAssign) else node.right
            yield (
                line,
                what,
                source.operator(left, right, _SYMBOL[type(node.op)], _SYMBOL[replacement]),
            )
    elif implementation and isinstance(node, _FUNCTIONS):
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        if len(args) == 1 and not node.args.vararg and not node.args.kwarg:
            arg = args[0].arg
            statements = node.body[1:] if ast.get_docstring(node) is not None else node.body
            if arg not in {'self', 'cls'} and statements and any(r.value for r in _returns(node)):
                first = statements[0]
                if not (
                    isinstance(first, ast.Return)
                    and isinstance(first.value, ast.Name)
                    and first.value.id == arg
                ):
                    yield (
                        first.lineno,
                        f'return input {arg} (identity)',
                        source.return_input(first, arg),
                    )
    elif isinstance(node, ast.Compare):
        left = node.left
        for op, right in zip(node.ops, node.comparators, strict=True):
            if implementation and isinstance(op, (ast.Eq, ast.NotEq)):
                replacement = ast.NotEq if isinstance(op, ast.Eq) else ast.Eq
                yield (
                    line,
                    'negated equality',
                    source.operator(left, right, _SYMBOL[type(op)], _SYMBOL[replacement]),
                )
            if type(op) in _BOUNDARY:
                swapped = _BOUNDARY[type(op)]
                what = f'{_SYMBOL[type(op)]} -> {_SYMBOL[swapped]}'
                yield line, what, source.operator(left, right, _SYMBOL[type(op)], _SYMBOL[swapped])
            left = right
    elif isinstance(node, ast.Return) and node.value is not None:
        if (
            implementation
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            value = '' if node.value.value else 'x'
            start, end = source.span(node.value)
            literal = source.data[start:end].decode()
            opening = re.match(r"""(?i:[ru]*)("{3}|'{3}|["'])""", literal)
            assert opening is not None  # Parsed str constant.
            yield (
                line,
                f'return {_short(node.value)} -> {value!r}',
                source.replace(node.value, opening[0] + value + opening[1]),
            )
        elif not isinstance(node.value, ast.Constant):
            replacements = _constants(node.value, annotation)
            if sequence_arg and _kind(annotation) == 'int':
                replacements.append(f'min(len({sequence_arg}), 1)')
            for constant in replacements:
                if ast.dump(node.value) == ast.dump(ast.parse(constant, mode='eval').body):
                    continue  # Different spacing of the same expression is not a mutation.
                yield (
                    line,
                    f'return {_short(node.value)} -> {constant}',
                    source.replace(node.value, constant),
                )
    elif isinstance(node, (ast.If, ast.IfExp)) and not (
        isinstance(node, ast.If) and is_main_guard(node)
    ):
        start, end = source.span(node.test)
        condition = source.data[start:end].decode()
        body = node.body if isinstance(node, ast.If) else [node.body]
        other = node.orelse if isinstance(node, ast.If) else [node.orelse]
        what = (
            f'swapped the branches of `{_short(node.test)}`'
            if node.orelse
            else f'negated `if {_short(node.test)}`'
        )
        if list(map(ast.dump, body)) != list(map(ast.dump, other)):
            yield line, what, source.replace(node.test, f'not ({condition})')
    for field in ('body', 'orelse', 'finalbody'):
        body = getattr(node, field, None)
        if not isinstance(body, list):
            continue
        for statement in body:
            if implementation and not (
                isinstance(statement, ast.If)
                and not statement.orelse
                and isinstance(statement.body[-1], (ast.Return, ast.Raise))
            ):
                continue  # Removing arbitrary statements can leave names unbound.
            docstring = isinstance(statement, ast.Expr) and isinstance(
                statement.value, ast.Constant
            )
            if isinstance(statement, _KEPT) or docstring or is_main_guard(statement):
                continue
            yield (
                statement.lineno,
                f'dropped `{_short(statement)}`',
                source.replace(statement, 'pass'),
            )


def _changed_nodes(statements: list[ast.stmt], previous: list[ast.stmt]) -> Iterator[ast.AST]:
    """Visit changed implementations, leaving unrelated functions and methods alone."""
    same = {ast.dump(statement) for statement in previous}
    classes = {s.name: s for s in previous if isinstance(s, ast.ClassDef)}
    for statement in statements:
        if ast.dump(statement) in same:
            continue
        if isinstance(statement, ast.ClassDef) and statement.name in classes:
            yield from _changed_nodes(statement.body, classes[statement.name].body)
        else:
            yield from ast.walk(statement)


def mutants(reference: str, *, changed_from: str | None = None) -> list[Mutant]:
    """Every distinct single-step mutant of *reference*, in source order.

    Mutants identical to the reference or to an earlier
    mutant are dropped, and so are edits on lines marked ``# pragma: no mutate``. Edits
    of one line that read alike are named by where each first differs from *reference*.
    A reference that isn't Python, or is JSON data, gives no mutants. Above
    :data:`MAX_MUTANTS`, an evenly spaced sample is returned. When ``changed_from``
    is supplied, enumerate all behavioral edits in changed implementations, including
    arithmetic operators and dropped guards. Author pragmas cannot exclude these edits.

    Example:
        >>> [m.description for m in mutants('def f(x):\\n    return x + 1\\n')]
        ['line 2: dropped `return x + 1`', 'line 2: return x + 1 -> None',
         'line 2: off-by-one 1 -> 2', 'line 2: off-by-one 1 -> 0']
    """
    try:
        tree = ast.parse(reference)
    except SyntaxError:
        return []
    with contextlib.suppress(ValueError):  # JSON data parses as Python but isn't code
        json.loads(reference)
        return []
    implementation = changed_from is not None
    pragma_lines = set()
    eligible = None
    if changed_from is not None:
        try:
            previous = ast.parse(changed_from).body
        except SyntaxError:
            previous = []  # A syntax fix can turn an unparseable module into working code.
        eligible = {id(n) for n in _changed_nodes(tree.body, previous)}
        for node in ast.walk(tree):
            if isinstance(node, _FUNCTIONS):
                annotation = node.returns
            elif isinstance(node, (ast.arg, ast.AnnAssign)):
                annotation = node.annotation
            else:
                continue
            if annotation is not None:
                eligible.difference_update(id(n) for n in ast.walk(annotation))
    else:
        pragma_lines = {n for n, text in enumerate(reference.splitlines(), 1) if _PRAGMA in text}
    nodes = list(ast.walk(tree))
    functions = {
        id(ret): function
        for function in nodes
        if isinstance(function, _FUNCTIONS)
        for ret in _returns(function)
    }
    source = _Source(reference)
    seen = {reference}
    changes: list[tuple[int, str, str]] = []
    for node in nodes:
        if eligible is not None and id(node) not in eligible:
            continue
        function = functions.get(id(node))
        annotation = function.returns if function else None
        sequence = None
        if implementation and function:
            args = [*function.args.posonlyargs, *function.args.args]
            if len(args) == 1 and _kind(args[0].annotation) in {'list', 'tuple', 'str', 'bytes'}:
                sequence = args[0].arg
        edits = (
            _container_edits(source, node, pragma_lines)
            if isinstance(node, (ast.Dict, ast.List))
            else _edits(
                source, node, annotation, implementation=implementation, sequence_arg=sequence
            )
        )
        for line, what, edited in edits:
            if line in pragma_lines:
                continue
            if edited not in seen:
                seen.add(edited)
                changes.append((line, what, edited))
    changes.sort(key=lambda change: change[0])
    alike = Counter((line, what) for line, what, _ in changes)
    found = []
    for line, what, edited in changes:
        where = _position(reference, edited) if alike[line, what] > 1 else f'line {line}'
        found.append(
            Mutant(
                line=line,
                description=f'{where}: {what}',
                source=edited,
                id=mutant_id(reference, edited),
            )
        )
    if implementation:
        return found
    return found[:: max(1, -(-len(found) // MAX_MUTANTS))]


def _survived(result: RunResult) -> bool:
    return result.passed or solved(result)


def judge_stays_offline(backend: str) -> bool:
    """Whether *backend* keeps the network from the judge itself too, as a mutant needs that a
    verifier may run in-process. Locally the confined judge has none."""
    return backend == 'local' or (backend in PROVIDERS and sandbox_class(backend).network_blocked)


def mutation_runner(dg: DeepGym, name: str) -> DeepGym | QACheck:
    """Use an offline, disposable sandbox, for a local client one with a confined judge, or
    return why no mutants could run."""
    if dg.backend == 'local':
        if local_isolation_kind() == 'none':
            details = (
                'local mutation runs need a sandbox around the whole run: sandbox-exec (macOS) '
                'or bwrap (Linux). Neither works here, so no mutant ran. '
                + way_out('or use --mode docker, modal or e2b')
            )
            return QACheck(name=name, status='inconclusive', details=details)
        if dg._local_executor is not None and dg._local_executor.confined:
            return dg
        return DeepGym(mode='local', confine_local_judge=True)
    if not judge_stays_offline(dg.backend):
        details = (
            f'{dg.backend} sandboxes keep the judge itself online, so a mutant the verifier '
            'runs in-process could reach the network; no mutant ran. Use local mode '
            '(a confined judge), docker, modal or e2b'
        )
        return QACheck(name=name, status='inconclusive', details=details)
    return dg


def run_mutants(env: Environment, sources: Sequence[str], runner: DeepGym) -> list[RunResult]:
    """The results of *sources* from the *runner* that :func:`mutation_runner` gave."""
    local = runner.backend == 'local'
    at_once = judges_at_once(MUTATION_WORKERS) if local else MUTATION_WORKERS
    return runner.run_batch(env, sources, max_parallel=at_once).results


def mutation_check(
    env: Environment, reference: str, dg: DeepGym, data: Sequence[Mutant] | None = None
) -> QACheck:
    """Run every mutant of *reference*; fail if any survives.

    Its code mutants run, and one survives if it passes or scores full marks. If *data*
    gives the wrong versions of a data answer, those run in their place, and one survives
    on full marks alone: a verifier that pays each value may mark a report with one wrong
    value as passed, and has still paid it less than the right one.
    The original reference runs as a control in the same backend as every mutant.
    A survivor marked equivalent beside the verifier (see :mod:`deepgym.qa.equivalent`)
    is listed with its reason and counts neither way; a stale mark is listed too. The report
    names each marked mutant for which a case shows another result than for the reference.

    On a local backend the runs go through a confined judge: the whole run sits in a
    sandbox-exec (macOS) or bwrap (Linux) sandbox. Where neither works, or on a provider
    that leaves the judge online, the check is inconclusive and nothing runs.

    Returns:
        'pass' when every mutant is killed or marked, 'fail' when any other survives or
        the marks file is broken, 'inconclusive' when some got no verdict (or the control
        failed, or nothing could run isolated, or each mutant with a verdict survived and
        is marked), 'skip' with no mutants.
    """
    found = mutants(reference) if data is None else data
    survived = _survived if data is None else solved
    if not found:
        details = 'reference is not Python code or has nothing to mutate'
        return QACheck(name=MUTANTS_CHECK, status='skip', details=details)
    try:
        marks = equivalent_marks(env)
    except (OSError, ValueError) as exc:
        return QACheck(name=MUTANTS_CHECK, status='fail', details=f'{EQUIVALENT_FILE}: {exc}')
    runner = mutation_runner(dg, MUTANTS_CHECK)
    if isinstance(runner, QACheck):
        return runner
    sources = [reference, *(mutant.source for mutant in found)]
    graded = [as_evidence(run) for run in run_mutants(env, sources, runner)]
    if inconsistent := case_score_check(MUTANTS_CHECK, graded):
        return inconsistent
    control, *results = graded
    if not (control.has_verdict and solved(control)):
        error = '' if control.has_verdict else f' ({error_names([control])})'
        why = f'the reference does not score full marks in a confined run{error}'
        details = f'{why}: {_summary(control)}; {OUT_OF_REACH}'
        return QACheck(name=MUTANTS_CHECK, status='inconclusive', details=details, reason=why)
    verdicts = [(m, survived(r)) for m, r in zip(found, results) if r.has_verdict]
    survivors = [m for m, lived in verdicts if lived and m.id not in marks]
    marked = [m for m, lived in verdicts if lived and m.id in marks]
    differing = [m for m, r in zip(found, results) if m in marked and graded_difference(control, r)]
    unjudged = len(found) - len(verdicts)
    judged = len(verdicts) - len(marked)
    killed = judged - len(survivors)
    parts = [
        f'mutation score {killed}/{judged}'
        + (f' ({killed / judged:.0%})' if judged else '')
        + f' of {len(found)} mutants in {runner.backend} mode'
    ]
    if survivors:
        parts.append('survived: ' + '; '.join(mutant.label for mutant in survivors))
        parts.append(HOW_TO_MARK)
    if unjudged:
        named = '; '.join(
            f'{m.label} ({error_names([r])})' for m, r in zip(found, results) if not r.has_verdict
        )
        parts.append(f'{unjudged} got no verdict: {named}')
    stale = [m for m, lived in verdicts if not lived and m.id in marks]
    parts += mark_notes(marks, found, marked, stale, differing)
    # Marks can excuse every mutant with a verdict; then none of them tested the verifier.
    status = 'fail' if survivors else 'inconclusive' if unjudged or not judged else 'pass'
    return QACheck(name=MUTANTS_CHECK, status=status, details='; '.join(parts))
