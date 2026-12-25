"""Find where a text holds any of many literal strings, overlapping ones included, in one pass
over it: an Aho-Corasick automaton, so the time is the text's length plus the strings' total
length, however many strings there are and however they overlap."""

from __future__ import annotations

import codecs
import re
from array import array
from collections.abc import Iterable, Iterator

# Python opens a codec's file at its first use. If no file is free then, and several threads ask
# at once, the codec stays unknown for good, and with it goes all redaction. So it is loaded now.
codecs.lookup('utf-32-le')

# A character's code point fits in 21 bits, so a state and a character make one dict key.
_SHIFT = 21
_CODE = (1 << _SHIFT) - 1
# How many characters of a path with no branch the scan reads in one comparison: each costs
# at most this many, so a long path that stops matching is never compared again and again.
_STRIDE = 64


class LiteralSpans:
    """The automaton of *values*: :meth:`find` gives the spans of a text that hold one."""

    def __init__(self, values: Iterable[str]) -> None:
        self._values = values = list(values)
        goto: dict[int, int] = {}  # state << _SHIFT | code point: the next state
        longest = array('i', [0])  # the longest value that ends at each state
        made_by, depth_of = array('i', [0]), array('i', [0])  # the value that made a state
        kids = bytearray(1)  # 1 when a state's one child is the state made right after it
        depths: list[list[int]] = []  # the keys of the states at each depth, for the links
        for index, value in enumerate(values):
            state = 0
            for depth, char in enumerate(value):
                key = state << _SHIFT | ord(char)
                child = goto.get(key)
                if child is None:
                    child = goto[key] = len(longest)
                    kids[state] = 1 if child == state + 1 else 2  # the newest state has none
                    longest.append(0)
                    made_by.append(index)
                    depth_of.append(depth + 1)
                    kids.append(0)
                    if depth == len(depths):
                        depths.append([])
                    depths[depth].append(key)
                state = child
            longest[state] = len(value)
        # Where each state goes on a character it has no transition for: its longest proper
        # suffix that is a state too, found from the parent's, so shallower states first.
        fail = array('i', bytes(4 * len(longest)))
        for keys in depths[1:]:
            for key in keys:
                child, code, back = goto[key], key & _CODE, fail[key >> _SHIFT]
                while back and (back << _SHIFT | code) not in goto:
                    back = fail[back]
                fail[child] = goto.get(back << _SHIFT | code, 0)
                longest[child] = max(longest[child], longest[fail[child]])
        # How many characters each state can read along its only path in one comparison: the
        # states it passes report no value and have one child each, all made by one value (a
        # state with other than one child reads none on its own).
        ahead = bytearray(len(longest))
        for state in range(len(longest) - 2, -1, -1):
            if kids[state] == 1:
                passed = not longest[state + 1]
                ahead[state] = min(ahead[state + 1] + 1, _STRIDE) if passed else 1
        self._goto, self._fail, self._longest, self._ahead = goto, fail, longest, ahead
        self._made_by, self._depth_of = made_by, depth_of
        # From the root, only a character a value starts with leads anywhere: the scan skips
        # to the next one at the speed of a regular expression's search.
        firsts = {chr(key & _CODE) for key in depths[0]} if depths else set()
        self._first = re.compile(f'[{"".join(map(re.escape, sorted(firsts)))}]' if firsts else '$^')

    def find(self, text: str) -> Iterator[tuple[int, int]]:
        """Each span of *text* that holds one of the values, overlapping ones merged as they
        come: the longest value that ends at each place, whose union is every place a value
        is. A later, longer value can reach back over a span already given."""
        goto, fail, longest, ahead = self._goto, self._fail, self._longest, self._ahead
        values, made_by, depth_of, first = self._values, self._made_by, self._depth_of, self._first
        # Each character's code point, a lone surrogate's too: values are keyed by ord().
        codes = memoryview(text.encode('utf-32-le', 'surrogatepass')).cast('I')
        state = start = end = at = 0
        while at < len(codes):
            if not state:
                if (skip := first.search(text, at)) is None:
                    break
                at = skip.start()
            stride, depth = ahead[state], depth_of[state]
            if stride and text.startswith(values[made_by[state + 1]][depth : depth + stride], at):
                at += stride
                state += stride
            else:
                code = codes[at]
                at += 1
                step = goto.get(state << _SHIFT | code)
                if step is None:
                    while step is None and state:
                        state = fail[state]
                        step = goto.get(state << _SHIFT | code)
                    if step is None:  # back at the root, on a character no value starts with
                        continue
                state = step
            if size := longest[state]:
                if at - size >= end:  # spans that only touch stay apart, as their text may
                    if end:
                        yield start, end
                    start = at - size
                elif at - size < start:
                    start = at - size
                end = at
        if end:
            yield start, end
