"""Right verifiers for ``test_own_copy.py`` whose comparison only looks like one for a change.

Each is the body of ``verify``, where ``sol`` is the answer. What its functions give is said at
``_Answer`` there.
"""

_SETTINGS = ("'csv'", "f'{3}'", '3', '-1', 'None', 'False', '(3, 3)')
LOOKALIKES = {
    f'a setting that is {value}, {how}': f"""
    setting = {value}
    at = sol.move(setting)
    {then.format(value)}
    """
    for value in _SETTINGS
    for how, then in {
        'or else 0': 'return float(at < 2) if setting == {} else 0',
        'beside the check': 'return float(at < 2 and setting == {})',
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
    'a text and a copy of it': """
        word = 'a'
        before = word[:]
        def ask(word, left):
            return ask(word, left - 1) if left else sol.move(word)
        at = ask(word, 2)
        return float(at < 2 and word == before)
    """,
    'a number as a text': """
        size = 3
        before = str(size)
        at = sol.move(size)
        return float(at < 2 and str(size) == before)
    """,
}
