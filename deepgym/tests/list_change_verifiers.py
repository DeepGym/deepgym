"""How a right verifier can change its own list, for ``test_own_copy.py``.

``at`` is the place that ``sol``, the answer, chose for its move: one that is free, or one that is
taken if the answer is a bad one. So only a right answer changes the board.
"""

_ROW = 'board = [0, 0, 1]\n'
_ROWS = 'board = [[0], [0], [1]]\n'
_PLAY = 'def play(cells, at):\n    cells[at] = 1\n'
_MOVE = 'def play(cells):\n    cells[at] = 1\n'
CHANGED = [
    (_ROW, 'board[at] = 1'),
    (_ROW, 'board[at:at + 1] = [1]'),
    (_ROW, 'if at < 2:\n    board[at] += 1'),
    (_ROW, 'board += [1] if at < 2 else []'),
    (_ROW, 'if at < 2:\n    del board[at]'),
    (_ROW, 'if at < 2:\n    board.pop(at)'),
    (_ROW, 'if at < 2:\n    board.append(1)'),
    (_ROW, 'before[at] = 1 if at < 2 else before[at]'),
    (_ROW, 'for board[at] in (1,):\n    pass'),
    # by a second name
    (_ROW, 'same = board\nsame[at] = 1'),
    (_ROW, 'same = board\nsame += [1] if at < 2 else []'),
    (_ROW, 'same = board or [0]\nsame[at] = 1'),
    (_ROW, 'same = board if board else [0]\nsame[at] = 1'),
    (_ROW, '(same := board)[at] = 1'),
    (_ROW, 'same, other = board, 5\nsame[at] = 1'),
    (_ROW, 'for same in (board,):\n    same[at] = 1'),
    (_ROW, 'put = board.insert\nif at < 2:\n    put(0, 1)'),
    ('board = same = [0, 0, 1]\n', 'same[at] = 1'),
    ('row = [0, 0, 1]\nboard = row\n', 'row[at] = 1'),
    ("row = [0, 0, 1]\nboard = {}.get('a', row)\n", 'row[at] = 1'),
    # in a function
    (_ROW, _PLAY + 'play(board, at)'),
    (_ROW, _PLAY + 'play(at=at, cells=board)'),
    (_ROW, 'def turn(at, cells):\n    cells[at] = 1\nturn(*(at, board))'),
    (_ROW, _PLAY + "play(**{'cells': board, 'at': at})"),
    (_ROW, _PLAY + 'step = play\nstep(board, at)'),
    (_ROW, 'def play(*parts):\n    parts[0][at] = 1\nplay(board)'),
    (_ROW, "def play(**parts):\n    parts['cells'][at] = 1\nplay(cells=board)"),
    (_ROW, 'def play(cells=board):\n    cells[at] = 1\nplay()'),
    (_ROW, 'def play():\n    board[at] = 1\nplay()'),
    (
        _ROW,
        'def play():\n    nonlocal board\n    board = [*before, 5] if at < 2 else board\nplay()',
    ),
    (_ROW, 'def same(cells):\n    return cells\nsame(board)[at] = 1'),
    (_ROW, 'def steps():\n    yield board\nfor cells in steps():\n    cells[at] = 1'),
    (_ROW, 'import operator\noperator.setitem(board, at, 1)'),
    (_ROW, 'random.seed(1)\nif at < 2:\n    random.shuffle(board)'),
    (_ROWS, 'if at < 2:\n    random.choice(board).append(5)'),
    (_ROW, 'list.__setitem__(board, at, 1)'),
    (_ROW, 'sum = lambda cells: at < 2 and cells.append(1)\nsum(board)'),
    (
        _ROW,
        'def play(cells):\n    print(cells)\nfrom operator import setitem as play\n'
        'play(board, at, 1)',
    ),
    (_ROW, 'from copy import copy as play\ndef play(cells):\n    cells[at] = 1\nplay(board)'),
    (_ROW, 'class Kit:\n    def play(self, cells):\n        cells[at] = 1\nKit().play(board)'),
    (_ROW, 'class Kit:\n    def count(self, cells):\n        cells[at] = 1\nKit().count(board)'),
    (_ROWS, 'def change(get):\n    get()[at][0] = 1\nchange(board.copy)'),
    ('def made():\n    return ROW\nROW = [0, 0, 1]\nboard = made()\n', 'ROW[at] = 1'),
    *(
        (
            f'def made():\n    {given}\n    return 0\nROW = [0, 0, 1]\n'
            'for board in made():\n    pass\n',
            'ROW[at] = 1',
        )
        for given in ('yield ROW', 'yield from (ROW,)')
    ),
    (
        'def made():\n    return random.choice(ROWS)\nROWS = [[0, 0, 1]]\nboard = made()\n',
        'ROWS[0][at] = 1',
    ),
    (
        'ROW = [0, 0, 1]\ndef on_the_row(function):\n    return lambda: ROW\n'
        '@on_the_row\ndef made():\n    return [5]\nboard = made()\n',
        'ROW[at] = 1',
    ),
    (_ROW, _MOVE + 'def played(first):\n    play(first())\n@played\ndef made():\n    return board'),
    # in a function that looks like one of the answer's
    (_ROW, _MOVE + 'sol.play = play\nsol.play(board)'),
    (_ROW, _MOVE + "setattr(sol, 'play', play)\nsol.play(board)"),
    (_ROW, _MOVE + "getattr(sol, 'missing', play)(board)"),
    (_ROW, _MOVE + "got = sol.table()\ngot['play'] = play\ngot['play'](board)"),
    (_ROW, _MOVE + "got = sol.table()\ngot['play'] = play\nstep = got['play']\nstep(board)"),
    (_ROW, _MOVE + 'got = sol.ordered([])\ngot.append(play)\nfor step in got:\n    step(board)'),
    (_ROW, _MOVE + 'got = sol.ordered([])\ngot.append(play)\n(step,) = got\nstep(board)'),
    (_ROW, _MOVE + 'step = sol.move\nmatch play:\n    case step:\n        step(board)'),
    (
        _ROW,
        'class Kit(Exception):\n    def __call__(self, cells):\n        cells[at] = 1\n'
        'step = sol.move\ntry:\n    raise Kit\nexcept Kit as step:\n    step(board)',
    ),
    (_ROW, "got = sol.table()['a']\nkeep = got.append\nkeep(board)\ngot[0][at] = 1"),
    (_ROW, "got = sol.table()['a']\ngetattr(got, 'append')(board)\ngot[0][at] = 1"),
    # in one that looks like Python's own
    (_ROW, _MOVE + 'import types\nkit = types.SimpleNamespace(count=play)\nkit.count(board)'),
    (
        'import types\nrow = [0, 0, 1]\nkit = types.SimpleNamespace(split=lambda: row)\n'
        'board = kit.split()\n',
        'row[at] = 1',
    ),
    ("row = [0, 0, 1]\nboard = json.loads('{}', object_hook=lambda _: row)\n", 'row[at] = 1'),
    (_ROW, 'one = [5]\ncopy.deepcopy(one, {id(one): board})[at] = 1'),
    ('board = [{1}, {2}]\n', 'json.dumps(board, default=lambda one: at < 2 and one.add(5))'),
    (
        'board = [{1}, {2}]\n',
        'class Kit(json.JSONEncoder):\n    def default(self, one):\n        at < 2 and one.add(5)\n'
        'json.dumps(board, cls=Kit)',
    ),
    (
        'def kit():\n    return 5\nkit.made = lambda: ROW\nROW = [0, 0, 1]\nboard = kit.made()\n',
        'ROW[at] = 1',
    ),
    # by what holds it, or a part of it
    (_ROW, "game = {'cells': board}\ngame['cells'][at] = 1"),
    (_ROW, 'games = []\ngames.append(board)\ngames[0][at] = 1'),
    (_ROW, 'games = []\ngames.append(board)\ngames.pop()[at] = 1'),
    (_ROW, 'games = []\ngames.append(board)\nat < 2 and games[0].append(1)'),
    (_ROW, "games = {}\ngames.update(a=board)\nat < 2 and games.get('a').append(1)"),
    (_ROW, "games = {}\ngames['a'] = board\ngames['a'][at] = 1"),
    (_ROW, "games = sol.table()\ngames.setdefault('b', board)[at] = 1"),
    (_ROW, "games = sol.table()\ngames['a'].append(board)\ngames['a'][-1][at] = 1"),
    (_ROW, 'class Game:\n    cells = board\nGame.cells[at] = 1'),
    (_ROW, 'class Game:\n    for cells in (board,):\n        pass\nGame.cells[at] = 1'),
    (_ROW, 'class Game:\n    def cells(self):\n        return board\nGame().cells()[at] = 1'),
    (_ROW, 'def game(): pass\ngame.cells = board\ngame.cells[at] = 1'),
    (_ROW, 'try:\n    assert 0, board\nexcept AssertionError as error:\n    error.args[0][at] = 1'),
    ('row = [0, 0, 1]\ntable = []\ntable.append(row)\nboard = table[0]\n', 'row[at] = 1'),
    ("table = {'a': [0, 0, 1]}\nboard = table['a']\n", "table['a'][at] = 1"),
    ("table = {'a': [0, 0, 1]}\nboard = table.get('a')\n", "table['a'][at] = 1"),
    ('class Game:\n    cells = [0, 0, 1]\nboard = Game.cells\n', 'Game.cells[at] = 1'),
    (_ROWS, 'board[at][0] = 1'),
    (_ROWS, 'for row in board[at:]:\n    row[0] = 1'),
    (_ROWS, 'list(board)[at][0] = 1'),
    (_ROWS, 'board.copy()[at][0] = 1'),
    (_ROWS, '[row for row in board][at][0] = 1'),
    (_ROWS, '{k: row for k, row in enumerate(board)}[at][0] = 1'),
    (_ROWS, 'sorted(board, key=lambda row: at < 2 and row.append(1) or 0)'),
    (
        _ROW,
        'def made(*cells):\n    return cells[0]\nsame = made(board)\n'
        'def made(one, two):\n    pass\nsame[at] = 1',
    ),
    (_ROWS, "more = {'key': lambda row: at < 2 and row.append(1) or 0}\nsorted(board, **more)"),
    (_ROWS, 'if at < 2:\n    max(board).append(at)'),
    # another list by the same name, or at another time
    (_ROW, 'board = [*before, 5] if at < 2 else before'),
    (_ROW, 'for board in ([at + 1, 0, 1] if at < 2 else before,):\n    pass'),
    (_ROW, "exec('board[at] = 1')"),
    (_ROW, "eval('board.insert(0, 1)' if at < 2 else '0')"),
    (_ROW, "locals()['board'][at] = 1"),
    (_ROW, "vars()['board'][at] = 1"),
    (_ROW, "global same\nsame = board\nglobals()['same'][at] = 1"),
]
"""How a verifier makes its board, and how it plays the move ``at`` that the answer chose."""
