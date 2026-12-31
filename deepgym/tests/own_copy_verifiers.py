"""Right verifiers for ``test_own_copy.py`` that compare a list of their own after the call.

Each is the body of ``verify``, where ``sol`` is the answer. What its functions give is said at
``_Answer`` there.
"""

OTHER_WAYS = {
    # what looks like the answer, but isn't
    'a helper changes it and returns what the answer gave': """
        board = [0, 0, 1]
        def play(cells):
            cells[sol.move(cells)] = 1
            return sol.move(cells)
        before = list(board)
        play(board)
        return float(board != before)
    """,
    'such a helper by another name': """
        board = [0, 0, 1]
        def play(cells):
            cells[sol.move(cells)] = 1
            return sol.move(cells)
        step = play
        before = list(board)
        step(board)
        return float(board != before)
    """,
    "an import by the name of the answer's": """
        board = [0, 0, 1]
        play = sol.move
        before = list(board)
        at = play(board)
        from operator import setitem as play
        play(board, at, 1)
        return float(board != before)
    """,
    # another variable by the same name, or another round
    'the name of a comprehension': """
        board = [1]
        def turn():
            before = list(board)
            return all(sol.is_so(board) is (board == before) for board in ([2], [3]))
        return float(turn())
    """,
    'the name of a lambda': """
        board = [1]
        def turn():
            before = list(board)
            return (lambda board: sol.is_so(board) is (board == before))([2])
        return float(turn())
    """,
    'a copy that is made again': """
        before = None
        for rows in ([1], [2], [2]):
            if sol.seen(rows) is not (rows == before):
                return 0.0
            before = list(rows)
        return 1.0
    """,
    'a copy of the round before': """
        for number, rows in enumerate(([1], [2])):
            if number == 0:
                before = list(rows)
            else:
                return float(sol.is_so(rows) is (rows == before))
    """,
    'two names at once, and another board elsewhere': """
        def turn():
            board = same = [0, 0, 1]
            before = list(board)
            same[sol.move(board)] = 1
            return float(board != before)
        board = []
        return turn()
    """,
    'a name given in a condition, and another board elsewhere': """
        row = [0, 0, 1]
        def turn():
            if (board := row):
                before = list(board)
                row[sol.move(board)] = 1
                return float(board != before)
        board = []
        return turn()
    """,
    'a function that is wrapped': """
        row = [0, 0, 1]
        def on_the_row(function):
            return lambda _: function(row)
        @on_the_row
        def turn(cells):
            before = list(cells)
            row[sol.move(cells)] = 1
            return float(cells != before)
        return turn([0, 0, 1])
    """,
    'a method by the name of a function': """
        row = [0, 0, 1]
        class Game:
            def turn(self, cells):
                before = list(cells)
                row[sol.move(cells)] = 1
                return float(cells != before)
        def turn(_, cells):
            return cells
        turn(5, [0, 0, 1])
        return Game().turn(row)
    """,
    'a loop that goes on while a function waits': """
        def turn():
            before = list(rows)
            at = sol.move(rows)
            yield
            yield float(at < 2 and rows != before)
        waiting = None
        for rows in ([1], [2]):
            if waiting:
                return next(waiting)
            waiting = turn()
            next(waiting)
    """,
    'a loop that goes on while an async function waits': """
        import asyncio
        async def both():
            waiting = None
            for rows in ([1], [2]):
                if waiting:
                    return await waiting
                async def turn():
                    before = list(rows)
                    at = sol.move(rows)
                    await asyncio.sleep(0)
                    return float(at < 2 and rows != before)
                waiting = asyncio.ensure_future(turn())
                await asyncio.sleep(0)
        return asyncio.run(both())
    """,
    'a name that the class around it has too': """
        rows = [2]
        class Game:
            rows = [1]
            def turn(self):
                before = list(rows)
                at = sol.move(rows)
                yield from (0,)
                yield from (float(at < 2 and rows != before),)
        turn = Game().turn()
        next(turn)
        rows = [3]
        return next(turn)
    """,
    # no copy, or not of this list
    'a place that gets another list': """
        table = [[0, 0, 1]]
        row = table[0]
        if sol.move(row) < 2:
            table[0] = [1, 0, 1]
        return float(row != table[0])
    """,
    'a key that becomes another one': """
        table, key = [[0, 0, 1], [5]], 0
        before = list(table[key])
        if sol.move(table[key]) < 2:
            [(key := 1) for _ in [5]]
        return float(table[key] != before)
    """,
    'a list written out with a function in it': """
        seen = []
        def turn():
            seen.append(1)
            return len(seen) // 3
        rows = [turn()]
        if sol.move(rows) < 2:
            turn()
        return float(rows != [turn()])
    """,
    'a reading that is another each time': """
        seen = []
        def turn(cells):
            seen.append(1)
            return len(seen) // 3
        rows = [3, 1]
        before = turn(rows)
        if sol.move(rows) < 2:
            turn(rows)
        return float(turn(rows) != before)
    """,
    'a text that is empty': """
        text = str()
        return float(sol.is_so(text) is not (str() == text))
    """,
    'two lists': """
        one, two = [1, 2], [2, 1]
        same = list(one)
        return float(sol.same(one, same) is (one == same) and not sol.same(one, two))
    """,
    'a look at the two before the call': """
        rows = [3, 1]
        before = list(rows)
        assert rows == before
        return float(sol.move(rows) < 2)
    """,
    'the right order': """
        rows = [2, 1]
        want = sorted(rows)
        return float(sol.is_so(rows) is (rows == want))
    """,
    'as many zeros': """
        rows = [2, 1]
        blank = [0 for _ in rows]
        return float(sol.is_so(rows) is (rows == blank))
    """,
    'as many zeros by a name': """
        rows, zero = [2, 1], 0
        blank = [zero for _ in rows]
        return float(sol.is_so(rows) is (rows == blank))
    """,
    'a part of it': """
        rows = [2, 0]
        full = [n for n in rows if n]
        return float(sol.is_so(rows) is (rows == full))
    """,
    'a place that is another each time': """
        table, seen = [[1], [2]], []
        def turn():
            seen.append(1)
            return len(seen) // 3
        before = list(table[turn()])
        return float(sol.is_so(table[turn()]) is (table[turn()] == before))
    """,
    'a copy that is none': """
        def list(items):
            return items[:1]
        rows = [2, 1]
        before = list(rows)
        return float(sol.is_so(rows) is (rows == before))
    """,
    'a copy by something else named copy': """
        class Kit:
            deepcopy = staticmethod(lambda rows: rows[:1])
        def turn(copy):
            rows = [2, 1]
            before = copy.deepcopy(rows)
            return float(sol.is_so(rows) is (rows == before))
        return turn(Kit)
    """,
    'an answer that gets only its length': """
        rows = [3, 1, 2]
        before = list(rows)
        at = sol.move(len(rows))
        return float(at < 2 and rows == before)
    """,
    'the files in a folder': """
        import os, tempfile
        place = tempfile.mkdtemp()
        before = os.listdir(place)
        if sol.move(place) < 2:
            os.mkdir(os.path.join(place, 'a'))
        return float(os.listdir(place) != before)
    """,
}
"""Whole verifiers, by how they could be taken for one that looks at a list that never changes."""

_LATER = {
    'a function': ('def ask():\n            return {}', 'ask()'),
    'a lambda': ('ask = lambda: {}', 'ask()'),
    'a generator': ('ask = ({} for _ in range(1))', 'next(ask)'),
    'an async function': (
        'async def asks():\n            return {}\n        ask = asks()',
        'asyncio.run(ask)',
    ),
}
OTHER_WAYS |= {
    f'{what} of the round before': f"""
    import asyncio
    ask = None
    for rows in ([1], [2]):
        if ask:
            return float({asked})
        before = list(rows)
        {made.format('sol.is_so(rows) is (rows == before)')}
    """
    for what, (made, asked) in _LATER.items()
}

_CALLS = {
    'by another name': ('cells', 'turns = [turn]; result = turns[0](row)'),
    'by map': ('cells', 'result = max(map(turn, [row]))'),
    'with a star': ('cells', 'result = turn(*[row])'),
    'with two stars': ('cells', "result = turn(**{'cells': row})"),
    'without an argument': ('cells=row', 'result = turn()'),
}
OTHER_WAYS |= {
    f'a function that is called {how}': f"""
    row = [0, 0, 1]
    def turn({parameters}):
        before = list(cells)
        row[sol.move(cells)] = 1
        return float(cells != before)
    {call}
    turn([0, 0, 1])
    return result
    """
    for how, (parameters, call) in _CALLS.items()
}
