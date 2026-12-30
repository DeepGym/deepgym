"""Find each name that stands with a value in a text, in the forms that files, code, commands and
their output have. Whether the value is a credential is for :mod:`deepgym.secret_finding` to say.

A text can be megabytes long, and made to hang a pattern. So each one here reads a run of any length
only once, however the rest of it fails: the run is taken whole (see `_NAME`), or nothing in it can
start the pattern again. Each has a line in `tests/test_named_values.py` that would hang it
otherwise, and a new one needs its own.

Nearly every text has no credential in it, so what counts then is how fast a pattern is where it
finds nothing. One that begins with a character or a set of them is tried only where one stands, any
other, such as one that begins with `^` or looks back first, at each character.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import islice, product
from typing import NamedTuple

# A name is taken whole: a lookahead reads it once, and no shorter one is tried after it. None but
# 2fa starts with a digit: in a table of times, 01T23 does.
_ONE_NAME = r'(?:2[Ff][Aa]|[A-Za-z_])[\w.-]*'
_NAME = rf'(?=(?P<name>{_ONE_NAME}))(?P=name)'
# A line of a file as it is, `NAME=value` or `"name": "value"`, or as an agent reads it, with its
# number.
_PLAIN_LINE = re.compile(
    r'\n[ \t]*(?:\d+[\t:\u2192][ \t]*)?(?:export[ \t]+)?["\']?[A-Za-z_][\w.-]*["\']?[ \t]*[:=]'
    r'[ \t]*["\']?[^\s"\'`]+?["\']?(?:[ \t]*,)?[ \t]*$'
)
# The same line, or `**Name:** value`, with the sign of a diff or of `sh -x`, a number, a list's
# dash, the sign of a comment, export, ENV or ARG before it, and a comment after it.
_LINE = (
    r'[ \t]*(?![ \t])(?:\d+[\t:\u2192-][ \t]*)?(?:[+-] +)?(?:(?:#+|//|;)[ \t]*)?'
    r'(?P<exported>(?:export|ENV|ARG)[ \t]+)?'
    rf'["\'*]{{0,2}}{_NAME}["\'*]{{0,2}}[ \t]*(?::\*+(?=[ \t])|[:=])[ \t]*(?P<quote>["\'`]?)'
    r'(?P<value>[^\s"\'`]+?)["\'`]?(?P<comma>[ \t]*,)?(?:[ \t]+(?:#|//).*)?[ \t]*$'
)
_WHOLE_LINES = (
    re.compile('\n[+-]?' + _LINE, re.M),
    # After the file, or the file and the line, that grep prints, or an npm registry's address.
    re.compile(
        r'\n(?=(?P<file>[^\s:=]+(?::(?:\d+(?:/[^\s:=]*)?:)?|-\d+-)))(?P=file)' + _LINE, re.M
    ),
)
# Without quotes: in front of a command, after `-e` or `--`, in a log or an address. In code it is
# an argument, which a comma ends, or a bracket that was opened before it. In a sentence a full stop
# does, and in a string within a string the `\n` of a line's end. A call with a space in it is read
# up to its bracket and is no value. So every try ends in one of these ways, and none is made again
# from a name inside what the last one read.
_IN_BRACKETS = r'\([^\s"\'`()]*\)|\[[^\s"\'`\[\]]*\]'
_BARE = (
    rf'{_NAME}=(?P<value>(?:[^\s"\'`&;()\[\]]|{_IN_BRACKETS})+?(?P<call>(?!{_IN_BRACKETS})[(\[])?)'
    r'(?(call)|(?P<comma>[,\]}:]{0,5})(?:[.]{3}|[.!?])?(?=[\s"\'`&;)\]]|\\[\\nrt]|,[\w.-]+=|$))'
)
# In quotes. A string of JavaScript that takes in others, `user-${id}`, is no value. If another
# quote seems to end it, it goes on up to the next backtick, over lines too (see `lines_with`).
# One with blanks in it is only looked at: another name with its value can begin in there.
_QUOTED = (
    r'(?P<quote>["\']|`(?![^`]*\$\{))(?:(?P<value>[^\s"\'`]+)["\'`]'
    r'|(?=(?P<spaced>[^\s"\'`]+(?:[ \t]+[^\s"\'`]+)+)(?P=quote)))'
)
_HALF_QUOTED = re.compile(r'[=:>|?][ \t]*[bBuU]?`[^\s"\'`]+["\'][^`\n]*$', re.M)
_DECIDES = re.compile(r'`|\$\{')  # whether that one is a value: it ends, or takes in another
# On a part of a line. None of these reads over its end: each is looked for in some lines only.
_ANYWHERE = (
    re.compile('\n[<>]' + _LINE, re.M),  # the headers that `curl -v` prints
    # In JSON, in an argument, in a comparison, as a default after `||`, or after `const`, with a
    # type or without. What follows the name is only looked at: after `Setup failed: ` the next name
    # stands where a type or a value would.
    re.compile(
        rf'(?<![\w-])(?:(?<!\.)|(?<=[\])]\.))["\']?{_NAME}["\']?[\])]?'
        r'(?=(?:\??[ \t]*:[\w&.<>\[\]|\' ]{1,60}(?==)|[ \t]+string(?=[ \t]*=))?'
        rf'[ \t]*(?::=|=>|[!=]?={{1,2}}|:|\|\||\?\?)[ \t]*[bBuU]?{_QUOTED}(?P<comma>\)?))'
    ),
    re.compile(rf'(?<![^\s"\'`?&;#,(\[{{])(?:--?)?{_BARE}'),
    # The same in the value of another, which the one above takes whole: `url=https://...?NAME=value`.
    # And after a colon: in what grep prints, `3:NAME=value`, and behind an npm registry's address.
    re.compile(f'[:?#]{_BARE}'),
    # As the value of another: `--env=NAME=value`.
    re.compile(rf'(?<![^\s"\'`])(?=(?P<of>[\w-]+=))(?P=of)["\'{{]{{0,2}}{_BARE}'),
    # At the end of a line, after other words: `API key: value`. A comma or a semicolon ends a
    # declaration, `pub token: Token,`.
    re.compile(
        rf'(?<=[ \t(:]){_NAME}(?:[ \t]\d+)?\*{{0,2}}[ \t]*:\*{{0,2}}[ \t]+'
        r'(?P<value>(?:[^\s"\'`()\[\]{}]|\([^\s"\'`()]*\)|\[[^\s"\'`\[\]]*\])+?)'
        r'(?<![,;])(?P<comma>[)\]}]{0,3})[ \t]*$',
        re.M,
    ),
    # A header in quotes. Without a space it is one only after its option: "token:execution".
    re.compile(
        r'(?<=["\'])(?:(?=[\w.-]+:[ \t])|(?<=-H["\'])|(?<=-H ["\'])|(?<=header ["\']))'
        rf'{_NAME}:[ \t]*(?P<value>[^\s"\'`]+)(?=["\'])'
    ),
    # A space between them: `--password VALUE`, `config NAME VALUE`, `ENV NAME VALUE` in an old
    # Dockerfile, and in the settings of Apache, nginx, Redis and `.netrc`.
    re.compile(
        r'(?=[c-])(?:(?<!\S)--|\bconfig(?:ure)?(?: +(?:set|-[\w-]+)){0,3} +)'
        rf'{_NAME} +(?P<quote>["\']?)(?P<value>[^\s"\'`-][^\s"\'`]*?)["\']?[.,;]?(?=\s|$)'
    ),
    re.compile(
        rf'(?:^[ \t]*(?:(?P<exported>ENV|SetEnv)|fastcgi_param|proxy_set_header)[ \t]+{_NAME}'
        r'|\b(?:requirepass|masterauth))[ \t]+["\']?(?P<value>[^\s"\'`]+?)["\']?(?(exported)|;?)'
        r'[ \t]*$',
        re.M,
    ),
    re.compile(  # in SQL, and in a sentence
        r'(?=[ipIP])(?i:password(?=[ \t]+["\'])|\bidentified(?:[ \t]+with[ \t]+\S+)?[ \t]+(?:as|by)'
        rf'(?=[ \t]+\'))[ \t]+{_QUOTED}'
    ),
    re.compile(rf'<(?!(?i:key)>){_NAME}>(?P<value>[^\s<>"\'`]+)</'),  # an element of XML
)
# With a blank beside the sign: a line of a file in a sentence, `it says NAME = value and more`. But
# far more often this is code, and the value a variable or a type, so only one with a digit is read.
# The word before `key` belongs to the name: API key, primary key.
_IN_A_SENTENCE = re.compile(
    rf'[\s"\'`,;(\[{{](?=(?P<name>(?:[A-Za-z]+ (?=(?i:keys?)[ \t:=]))?{_ONE_NAME}))(?P=name)'
    r'(?:[ \t]+=[ \t]*|=[ \t]+|[ \t]?:[ \t]+)'
    r'(?=[^\s"\'`&;()\[\]]*[0-9])(?P<value>[^\s"\'`&;()\[\]]+?)(?P<comma>[,}:]{0,5})'
    r'(?:[.]{3}|[.!?])?(?=[\s"\'`&;)\]]|\\[\\nrt]|$)'
)
# These can go on over the end of a line, so each is looked for in the whole text.
_OVER_LINES = (
    # The arguments of setenv, set, addHeader and others, and an option in a list of arguments.
    re.compile(
        r'(?=[aehps"\'AEHPS])'
        r'(?:(?i:add|append|env|environ\.get|header|put|set)\w{0,30}\(\s*["\']|(?P<option>["\']--?))'
        rf'{_NAME}["\'],\s*(?P<quote>["\'])(?(option)(?!-))(?P<value>[^\s"\'`]+)["\']'
    ),
    # Name and value apart: `name: DB_PASSWORD`, and `value: ...` after it or up to four lines on.
    re.compile(
        rf'(?:name|Name|key|Key)["\']?[ \t]*[:=][ \t]*["\']?(?:/[\w./-]*/)?{_NAME}["\']?,?[ \t]*'
        r'(?:\n\s*(?:["\']?\w+["\']?[ \t]*:[^\n]*\n\s*){0,3})?["\']?\w*[Vv]alue["\']?'
        r'[ \t]*[:=][ \t]*(?P<quote>["\']?)(?P<value>[^\s"\'`]+)'
    ),
    re.compile(r'login(?<=\blogin)\s+\S+\s+password\s+(?P<value>[^\s"\'`]+)'),
)
# What is on the line of a form that has no name for a secret in it (see `lines_with`). COOKIE in
# small letters is cookıe where a program speaks Turkish.
FORM_WORDS = r'cook[iı]e|ident|-b(?<!\S-b)'
# A cookie is a key whatever its name. What the browser is told about it is none.
_COOKIES = re.compile(
    r'(?=[cC-])(?:(?i:\bcookie["\']?[ \t]*[:=]|--cookie[ =])[ \t]*["\']?(?P<all>[^"\'\n]+)'
    r'|(?<!\S)-b[ \t]*["\']?(?P<given>[\w.-]+=[^"\'\n]+))'
)
_COOKIE = re.compile(
    r'(?i)(?<![\w.-])(?!(?:domain|expires|max-age|path|samesite)=)(?P<name>[\w.-]+)=(?P<value>[^\s;,]+)'
)
# And what else a terminal is told in a text, as it stands or as JSON spells it.
COLOUR = re.compile(r'(?:\x1b|\\u001[bB])\[[\d;?]*[A-Za-z]')
_NEXT_LINE = re.compile(r'\s*[^\n]*\n?')  # with the blank ones before it
_LINE_END = re.compile(r'(?:\\+[nrt])+\\*')  # as a string within a string shows it


class NamedValue(NamedTuple):
    """A name with its value, and what stands around the two."""

    name: str
    value: str
    before: str  # what stands before the value, from the name on
    quoted: bool
    exported: bool
    comma: bool  # or a bracket: it ends an argument
    whole_line: bool
    plain: bool  # nothing else on the line
    in_a_sentence: bool = False  # or in a line of code


def lines_with(words: re.Pattern[str], text: str, after: int = 0) -> str:
    """The lines of *text* that have one of *words*, and as many lines *after* each, not counting
    blank ones. The words are in small letters, but NUL is PAT, a word only in capitals. After a
    half quoted value come the lines up to where it is decided whether it is one."""
    kept: list[str] = []
    end = at = 0
    # `passed` is no `pass`, and the output of tests has it on every line. With the space after it:
    # in MOTDEPASSEDeTest the D begins the next word.
    low = text.replace('passed', ' ' * 6).replace('PASSED ', ' ' * 7)
    low = low.replace('PAT', '\0' * 3).lower()
    if len(low) != len(text):  # a letter that is two in small letters
        return text
    while match := words.search(low, at):
        first = low.rfind('\n', 0, match.start()) + 1
        at = last = low.find('\n', match.end()) + 1 or len(low)
        for line in islice(_NEXT_LINE.finditer(text, at), after):
            last = line.end()
        if _HALF_QUOTED.search(text, first, at) and (there := _DECIDES.search(text, at)):
            last = text.find('\n', there.end()) + 1 or len(text)
        kept.append(text[max(first, end) : last])
        end = max(end, last)
    return ''.join(kept)


def named_values(
    text: str, words: re.Pattern[str], *, joined: bool = False
) -> Iterator[NamedValue]:
    """Each name with its value in *text*. The same two can come more than once. Where they are not
    all of a line, a name that has none of *words* in it (see :func:`lines_with`) can be left out:
    to look for some words first costs much less than to look for every form. A text *joined* from
    pieces has no sentence: the lines of a diff follow each other there without a blank."""
    # A line can end in `\r` alone, in a progress bar, and in NUL, in a process's environment.
    text = '\n' + COLOUR.sub('', text.replace('\r', '\n').replace('\0', '\n'))
    forms = [*product(_WHOLE_LINES, [text])]
    if lines := lines_with(words, text):
        forms += [*product(_OVER_LINES, [text]), *product(_ANYWHERE, ['\n' + lines])]
        if not joined:
            forms.append((_IN_A_SENTENCE, '\n' + lines))
    for form, where in forms:
        for match in form.finditer(where):
            part = match.groupdict()
            if part.get('call'):
                continue
            name = part.get('name')  # Redis, `.netrc` and SQL have none but a word of their own
            whole_line = form in _WHOLE_LINES
            read = 'value' if part['value'] else 'spaced'
            value = part[read]
            if '\\' in value and _LINE_END.fullmatch(value, value.index('\\')):
                value = value[: value.index('\\')].removesuffix(',')
            yield NamedValue(
                name=name or 'password',
                value=value,
                before=where[match.start('name') if name else match.start() : match.start(read)],
                quoted=bool(part.get('quote')),
                exported=bool(part.get('exported')),
                comma=bool(part.get('comma')) or where.startswith(')', match.end()),
                whole_line=whole_line,
                plain=form is _WHOLE_LINES[0] and _PLAIN_LINE.match(match.group()) is not None,
                in_a_sentence=form is _IN_A_SENTENCE,
            )
    for header in _COOKIES.finditer(lines):
        for cookie in _COOKIE.finditer(header['all'] or header['given']):
            name, value = cookie.groups()
            yield NamedValue(f'{name}_cookie_key', value, f'{name}=', *[False] * 5)
