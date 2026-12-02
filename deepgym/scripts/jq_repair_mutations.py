"""Single-site jq mistakes for the operators used in the command-repair pack."""

import json
import re
from collections.abc import Iterator

_NAME = r'[A-Za-z_][A-Za-z_0-9]*'
_PATH = rf'(?:\.{_NAME})+'
_INDEX = re.compile(rf'(?P<base>{_PATH}|\.)\[\s*(?P<index>-1|0)?\s*\]')
_CALL = re.compile(r'(?<![\w.$@])(?P<name>select|sort_by|map|walk|with_entries|min_by|max_by)\s*\(')
_REDUCER = re.compile(r'(?<![\w.$@])(?:first|last|min|max)\b')


def _code(program: str) -> str:
    """Mask literal text and comments while leaving jq string interpolations visible."""
    mask = list(program)
    quoted = False
    interpolations: list[int] = []
    i = 0
    while i < len(program):
        char = program[i]
        if quoted and char == '\\':
            if program.startswith('\\(', i):
                mask[i] = ' '
                interpolations.append(1)
                quoted = False
            else:
                mask[i : i + 2] = '~' * len(program[i : i + 2])
            i += 2
            continue
        if char == '"':
            quoted = not quoted
        elif quoted:
            mask[i] = '~'
        elif char == '#':
            end = program.find('\n', i)
            if end == -1:
                end = len(program)
            mask[i:end] = ' ' * (end - i)
            i = end
            continue
        elif interpolations:
            if char == '(':
                interpolations[-1] += 1
            elif char == ')':
                interpolations[-1] -= 1
                if interpolations[-1] == 0:
                    interpolations.pop()
                    quoted = True
        i += 1
    return ''.join(mask)


def _end_call(code: str, start: int) -> int:
    depth = 1
    for i in range(start, len(code)):
        if code[i] == '(':
            depth += 1
        elif code[i] == ')':
            depth -= 1
            if not depth:
                return i + 1
    raise ValueError('unclosed jq call')


def _scalar_paths(value: object, path: str = '') -> Iterator[tuple[str, object]]:
    if isinstance(value, dict):
        for key, child in value.items():
            field = key if re.fullmatch(_NAME, key) else json.dumps(key)
            yield from _scalar_paths(child, f'{path}.{field}')
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _scalar_paths(child, f'{path}[{index}]')
    else:
        yield path or '.', value


def _record_keys(source: object, path: str) -> dict[str, bool]:
    """Map every observed scalar path to whether it has a numeric value in any record."""
    records = source
    for part in re.findall(_NAME, path):
        if not isinstance(records, dict):
            raise ValueError(f'jq collection path {path} does not resolve to an array')
        records = records[part]
    if not isinstance(records, list):
        raise ValueError(f'jq collection path {path} does not resolve to an array')
    keys: dict[str, bool] = {}
    for record in records:
        for key, value in _scalar_paths(record):
            keys[key] = keys.get(key, False) or type(value) in (int, float)
    return keys


def mutations(reference: str, source: object) -> dict[str, str]:
    """Generate executable alternatives, without deciding equivalence from sample outputs."""
    code = _code(reference)
    variants = {}

    def replace(label: str, start: int, end: int, text: str) -> None:
        variants[f'{label}@{start}'] = reference[:start] + text + reference[end:]

    def negated_extrema(base: str, start: int, end: int, keys: dict[str, bool]) -> None:
        for key, numeric in sorted(keys.items()):
            if numeric:
                for op in ('min', 'max'):
                    replace(f'{op}_negated{key}', start, end, f'({base} | {op}_by(-{key}))')

    for match in _INDEX.finditer(code):
        start, end = match.span()
        base, index = match.group('base', 'index')
        for label, selector in (
            ('first', '0'),
            ('last', '-1'),
            ('iterate', ''),
            ('drop_last_member', ':-1'),
        ):
            if selector != (index or ''):
                suffix = '[]' if label == 'drop_last_member' else ''
                replace(label, start, end, f'{base}[{selector}]{suffix}')
        if index:
            replace('truncate_before_selector', start, end, f'({base}[:-1])[{index}]')
            if code[:start].strip():
                raise ValueError('unsupported indexed collection scope')
            keys = _record_keys(source, base)
            field = re.match(_PATH, code[end:])
            if field:
                keys.setdefault(field[0], False)
            negated_extrema(base, start, end, keys)
            for operation in ('min', 'max'):
                replace(operation, start, end, f'({base} | {operation})')
                for key in sorted(keys.keys() - {'.'}):
                    replace(f'{operation}{key}', start, end, f'({base} | {operation}_by({key}))')

    for match in _REDUCER.finditer(code):
        start, end = match.span()
        call = re.match(r'\s*\(', code[end:])
        if call:
            body = end + call.end()
            end = _end_call(code, body)
            arg = reference[body : end - 1]
            truncated = f'{match[0]}(([{arg}] | .[:-1])[])'
        else:
            truncated = f'(.[:-1] | {match[0]})'
            if not code[:start].strip() and isinstance(source, list):
                negated_extrema('.', start, end, _record_keys(source, '.'))
        replace('truncate_before_selector', start, end, truncated)
        for alternative in ('first', 'last', 'min', 'max'):
            if alternative == match[0]:
                continue
            expression = alternative
            if call:
                if alternative in ('min', 'max'):
                    expression = f'([{arg}] | {alternative})'
                else:
                    expression = f'{alternative}({arg})'
            replace(alternative, start, end, expression)

    for match in _CALL.finditer(code):
        name = match['name']
        start = match.start()
        end = _end_call(code, match.end())
        arg = reference[match.end() : end - 1]
        if name == 'select':
            replace('drop_predicate', start, end, '.')
        elif name == 'walk':
            replace('skip_recursion', start, end, f'({arg})')
            preorder = (
                '(def visit(f): f | if type == "object" then map_values(visit(f)) '
                'elif type == "array" then map(visit(f)) else . end; '
                f'visit({arg}))'
            )
            replace('top_down_walk', start, end, preorder)
        elif name == 'with_entries':
            replace('skip_entry_transform', start, end, '.')
        elif name == 'map':
            replace('truncate_before_map', start, end, f'(.[:-1] | {reference[start:end]})')
            replace('positional_drop_last', start, end, '(if length > 1 then .[:-1] else . end)')
            replace('drop_last_mapped', start, end, f'({reference[start:end]} | .[:-1])')
        elif name in ('min_by', 'max_by'):
            replace('truncate_before_selector', start, end, f'(.[:-1] | {reference[start:end]})')
            if not code[:start].strip() and isinstance(source, list):
                negated_extrema('.', start, end, _record_keys(source, '.'))
            for alternative in ('first', 'last', 'min_by', 'max_by'):
                if alternative != name:
                    expr = f'{alternative}({arg})' if alternative.endswith('_by') else alternative
                    replace(alternative, start, end, expr)
        else:  # The pack sorts a named collection with one dot-path key.
            target = re.search(rf'({_PATH})\s*\|=\s*$', code[:start])
            key = arg.strip()
            if (not target and code[:start].strip()) or not re.fullmatch(_PATH, key):
                raise ValueError('unsupported jq sort scope or key')
            keys = _record_keys(source, target[1] if target else '.')
            for other in sorted(keys.keys() - {key}):
                replace(f'sort{other}', start, end, f'sort_by({other})')
                replace(f'primary{other}', start, end, f'sort_by({other}, {key})')
            replace('skip_sort', start, end, '.')
            replace('reverse_sort', start, end, f'({reference[start:end]} | reverse)')
            replace('nulls_last', start, end, f'sort_by([{key} == null, {key}])')
            replace('drop_last_sorted', start, end, f'({reference[start:end]} | .[:-1])')
            replace('truncate_before_sort', start, end, f'(.[:-1] | {reference[start:end]})')

    for match in re.finditer(r'(?<![\w.$@])if\s+((?:(?!\b(?:if|then)\b).)+?)\s+then\b', code, re.S):
        start, end = match.span(1)
        for truth in ('true', 'false'):
            replace(f'predicate_{truth}', start, end, truth)
        for op in re.finditer(r'\s+(?:and|or)\s+', code[start:end]):
            left = code[start : start + op.start()]
            if left.count('(') == left.count(')'):
                replace(
                    f'keep_left_{op.start()}', start, end, reference[start : start + op.start()]
                )
                replace(f'keep_right_{op.start()}', start, end, reference[start + op.end() : end])

    # Materialize the stream here so dropping the last result also works for scalar outputs.
    if not variants:
        raise ValueError('no supported structural mutation site in jq reference')
    variants['drop_last_output'] = f'[{reference}\n] | .[:-1][]'
    return variants
