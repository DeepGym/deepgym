"""What stands under a name with `key` in it and is plainly no secret: keys that are pressed, and
the id of a record. Agents write both in their calls, and whoever trains on a recorded run needs
them as they were."""

from __future__ import annotations

import re

# Keys of a keyboard that are pressed together: Shift+Tab, ctrl+alt+Delete, CmdOrCtrl+K.
_PRESSED = re.compile(
    r'(?i)(?:(?:alt(?:gr)?|cmd(?:orctrl)?|command(?:orcontrol)?|control(?:ormeta)?|ctrl|fn|meta'
    r'|option|shift|super|win(?:dows)?)(?:_[lr])?\+)+(?:[a-z_]{1,20}[0-9]{0,2}|\S)$'
)
# A few capitals and a number, INV0001234, a time, a ULID, or the id that MongoDB gives, which
# begins with the time.
_RECORD = re.compile(
    r'(?:[A-Z]{1,3}[0-9]{5,}|[0-9]{4}(?:-[0-9]{2}){2}T[0-9:.]+(?:Z|[+-][0-9:]+)?'
    r'|01[0-9A-HJKMNP-TV-Z]{24}|[56][0-9a-f]{23})$'
)


def pressed_keys(value: str) -> bool:
    """Whether *value* is keys of a keyboard that are pressed together."""
    return '+' in value and _PRESSED.match(value) is not None


def record_id(value: str) -> bool:
    """Whether *value* has the form of a record's id, and of no key that a service gives out. A UUID
    is left out: some services give those out as keys."""
    return _RECORD.match(value) is not None
