"""Slips for ``test_own_copy.py``: verifiers that look at their own list for what the answer did.

Each is the body of ``verify``, where ``sol`` is the answer. ``# here`` is behind the comparison.
"""


def slip(
    made: str = 'rows = [3, 1, 2]',
    kept: str = 'before = list(rows)',
    asked: str = 'sol.ordered(rows)',
    then: str = 'pass',
    same: str = 'rows == before',
) -> str:
    """A verifier that means to see whether the answer left its input alone."""
    return '\n'.join([made, kept, asked, then, f'return float({same})  # here'])


SLIPS = [
    slip(),
    slip(kept='before = rows.copy()'),
    slip(made="text = '3 1'\nrows = [*text.strip(), *text.split(), *text.splitlines()]"),
    slip(kept='before: list = rows[:]'),
    slip(kept='before = copy.deepcopy(rows)'),
    slip(kept='before = [n for n in rows]'),
    slip(kept='from copy import deepcopy as twin\nbefore = twin(rows)'),
    slip(made='rows = [[3, 1], [2]]', kept='before = [row[:] for row in rows]'),
    slip(kept='before = repr(rows)', same='repr(rows) == before'),
    slip(
        kept='import json as js\nbefore = js.dumps(rows, sort_keys=True)',
        same='js.dumps(rows, sort_keys=True) == before',
    ),
    slip(
        kept='import json.decoder\nbefore = json.dumps(rows)',
        same='json.dumps(rows) == before',
    ),
    slip(kept='pass', same='[3, 1, 2] == rows'),
    slip(made="rows = {'a': 3}", kept='pass', same="rows == {'a': 3}"),
    slip(made='rows = {3, 1}', kept='pass', same='rows == {3, 1}'),
    *(
        slip(kept='pass', then=looked, same=said)
        for looked, said in {
            'left_alone = rows == [3, 1, 2]  # here': 'left_alone',
            'log.append(rows == [3, 1, 2])  # here': 'all(log)',
            "box['left alone'] = rows == [3, 1, 2]  # here": 'all(box.values())',
            'if rows == [3, 1, 2]:  # here\n    log.append(1.0)': 'sum(log)',
            'if rows != [3, 1, 2]:  # here\n    log.append("changed")': 'not log',
        }.items()
    ),
    *(
        slip(kept=f'before = {name}(rows)', same=f'before == {name}(rows)')
        for name in ('len', 'sorted', 'str', 'tuple')
    ),
    # how the answer gets it
    slip(asked='got = sol.ordered(rows=rows)'),
    slip(asked='got = sol.flat([rows])'),
    slip(asked='sol.insert(rows, 4)'),
    slip(asked='sol.ordered(*(rows,))'),
    slip(asked="sol.ordered(**{'rows': rows})"),
    slip(asked="getattr(sol, 'ordered')(rows)"),
    slip(asked='ordered = sol.ordered\nordered(rows)'),
    slip(asked='basket = sol.basket()\nbasket.load(rows)'),
    slip(asked='def run(cells):\n    return sol.ordered(cells)\nrun(rows)'),
    slip(
        asked='from deepgym_solution import load_files\n'
        "driver = load_files({}, 'driver.py')\ndriver.insert(rows, 4)"
    ),
    # what the verifier does with it besides
    slip(then='def long(cells):\n    return len(cells)\nlong(cells=rows)\nlong(sol.table())'),
    slip(then='for one in rows:\n    pass\nfor one in sol.table():\n    pass'),
    slip(then='total = len(rows)\ntotal += 1'),
    slip(then='class Pot:\n    def __repr__(self):\n        return "a pot"\nlog.append(Pot())'),
    slip(then='if rows:\n    pass\nwhile rows:\n    break\nassert rows\nrows'),
    slip(then='[rows for rows in (5,)], {rows for rows in (5,)}, {rows: 5 for rows in (5,)}'),
    slip(then='def left():\n    return rows == before', same='left()').replace(
        'rows == before', 'rows == before  # here'
    ),
    slip(same='rows == before').replace('return float(', 'assert (') + '\nreturn 1.0',
]
WHOLE = [
    (
        """
        rows = [3, 1, 2]
        if sol.ordered(rows) != [1, 2, 3] or rows != [3, 1, 2]:  # here
            return 0.0
        return 1.0
        """,
        'rows',
    ),
    (
        """
        def one():
            rows = [3, 1, 2]
            before = sorted(rows)
            return sol.ordered(rows) == before
        def two():
            rows = [3, 1, 2]
            before = list(rows)
            sol.ordered(rows)
            return rows == before  # here
        return float(one() and two())
        """,
        'rows',
    ),
    (
        """
        rows = [3, 1, 2]
        def unchanged():
            before = list(rows)
            sol.ordered(rows)
            return rows == before  # here
        return float(unchanged())
        """,
        'rows',
    ),
    (
        """
        rows = [3, 1, 2]
        def graded():
            before = list(rows)
            sol.ordered(rows)
            def left_alone():
                return rows == before  # here
            return left_alone()
        return float(graded())
        """,
        'rows',
    ),
    (
        """
        table = [[2], [3, 1]]
        before = list(table[-1])
        sol.ordered(table[-1])
        return float(table[-1] == before)  # here
        """,
        'table[-1]',
    ),
    (
        """
        CASES = [{'rows': [3, 1, 2], 'want': [1, 2, 3]}, {'rows': [], 'want': []}]
        for case in CASES:
            before = list(case['rows'])
            if sol.ordered(case['rows']) != case['want']:
                return 0.0
            if case['rows'] != before:  # here
                return 0.0
        return 1.0
        """,
        "case['rows']",
    ),
    (
        """
        CASES = {'some': [3, 1, 2], 'none': []}
        results = {}
        for name, rows in CASES.items():
            before = list(rows)
            got = sol.ordered(rows)
            results[name] = got == sorted(before) and rows == before  # here
        return sum(results.values()) / len(results)
        """,
        'rows',
    ),
    (
        """
        def left_alone(basket, *, rng):
            size = rng.randint(4, 6)
            rows = rng.sample(range(99), size)
            before = list(rows)
            basket.load(rows)
            return rows == before  # here
        rng = random.Random(3)
        basket = sol.basket()
        return float(left_alone(basket, rng=rng))
        """,
        'rows',
    ),
    (
        """
        def cases():
            rows = [3, 1, 2]
            before = list(rows)
            sol.ordered(rows)
            yield rows == before  # here
        return float(all(cases()))
        """,
        'rows',
    ),
    (
        """
        failures = []
        def check(name, rows, want):
            before = list(rows)
            got = sol.ordered(rows)
            if got != want:
                failures.append(f'{name}: {got}')
            if rows != before:  # here
                failures.append(f'{name}: changed {rows}')
        check('some', [3, 1, 2], [1, 2, 3])
        check(want=[], rows=[], name='none')
        return float(not failures)
        """,
        'rows',
    ),
    (
        """
        def made(number):
            if number > 2:
                return
            return [3, 1, 2][number:]
        def graded():
            cases = []
            for number, rows in enumerate((made(0), made(2) + [4])):
                before = list(rows)
                got = sol.ordered(before)
                cases.append({'input': rows, 'passed': got == sorted(rows)})
                cases.append({'id': number, 'passed': rows == before})  # here
            return cases
        return float(all(case['passed'] for case in graded()))
        """,
        'before',
    ),
]
READINGS = (
    'abs(rows[0]); all(rows); any(rows); bool(rows); copy.deepcopy(rows); float(rows[0]); '
    'int(rows[0]); isinstance(rows, list); json.dumps(rows); json.loads(str(rows)); len(rows); '
    'print(rows); range(rows[0]); repr(rows); round(rows[0]); str(rows); type(rows); f"{rows}"; '
    '-rows[0]; copy.copy(rows); dict(a=rows); enumerate(rows); list(rows); max(rows); min(rows); '
    'reversed(rows); set(rows); sorted(rows); sum(rows); tuple(rows); zip(rows, rows); '
    'rows.count(1); rows.index(1); rows.copy(); rows[1:]; [0, 1, 2, 3][len(rows)]; rows or 5; '
    'rows if rows else 5; {*rows}; {n for n in rows}; {n: 5 for n in rows}; '
    "{'a': rows}.get('a'); {'a': rows}.items(); {'a': rows}.keys(); {'a': rows}.values(); "
    'seen.add(rows[0]); log.append(rows); log.extend(rows); log.insert(0, rows); '
    'box.update(a=rows)'
).split('; ')
LISTS = (
    "'3 1 2'.split(); '3\\n1'.splitlines(); list(' 31 '.strip()); json.loads('[3, 1, 2]'); "
    "json.load(io.StringIO('[3, 1, 2]')); [n for n in range(3)]; {'a': [3, 1]}['a']; "
    "[3, 1] + [2]; '3 1'.upper().split(); [[3, 1]].pop(); [3 < 4, -1]; [f'{3}', '1']; "
    'random.sample(range(9), 3); [random.choice([3, 1]) for _ in range(3)]'
).split('; ')
