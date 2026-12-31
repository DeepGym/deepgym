"""Right verifiers for ``test_own_copy.py`` whose comparison only looks like one for a change.

Each is the body of ``verify``, where ``sol`` is the answer. What its functions give is said at
``_Answer`` there.
"""

_SETTINGS = ("'csv'", "f'{3}'", '3', '-1', 'None', 'False', '(3, 3)')
LOOKALIKES = {
    f'a setting that is {value}, {how}': f'setting = {value}\n{then.format(value)}'
    for value in _SETTINGS
    for how, then in {
        'or else 0': 'at = sol.move(setting)\nreturn float(at < 2) if setting == {} else 0',
        'beside the check': 'at = sol.move(setting)\nreturn float(at < 2 and setting == {})',
        'before the check': 'sol.move(setting)\nif setting != {}:\n    return 0.0\n'
        'return float(sol.move(5) < 2)',
        'as a text': 'before = str(setting)\nat = sol.move(setting)\n'
        'return float(at < 2 and str(setting) == before)',
    }.items()
}
"""Whole verifiers, by what is compared in them."""

LOOKALIKES |= {
    'a setting out of a dict': """
        known = {'mode': 'csv'}
        mode = known['mode']
        at = sol.move(mode)
        return float(at < 2 and mode == known['mode'])
    """,
    'a setting out of a dict, before the check': """
        known = {'mode': 'csv'}
        mode = known['mode']
        sol.move(mode)
        if mode != known['mode']:
            return 0.0
        return float(sol.move(5) < 2)
    """,
    'a number by chance': """
        size = random.choice([3])
        sol.move(size)
        if size != 3:
            return 0.0
        return float(sol.move(5) < 2)
    """,
    'a text and a copy of it': """
        word = 'a'
        before = word[:]
        def ask(word, left):
            return ask(word, left - 1) if left else sol.move(word)
        at = ask(word, 2)
        return float(at < 2 and word == before)
    """,
    'the same reading in another order': """
        rows = [3, 1, 2]
        down = False
        before = sorted(rows, reverse=down)
        said = sol.is_so(rows)
        down = True
        return float(said is (sorted(rows, reverse=down) == before))
    """,
    'which reading gives the wanted text': """
        data = {'a': [1]}
        indent = 2
        want = json.dumps(data, indent=indent)
        at = sol.move(data)
        right = [indent for indent in (0, 1, 2) if json.dumps(data, indent=indent) == want]
        return float(right == [at + 2])
    """,
}
