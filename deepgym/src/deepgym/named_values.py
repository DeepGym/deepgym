"""Find each name that stands with a value in a text, in the forms that files, code, commands and
their output have. Whether the value is a credential is for :mod:`deepgym.secret_finding` to say.

A text can be megabytes long, and made to hang a pattern. So each one here reads a run of any length
only once, however the rest of it fails: the run is taken whole (see `_NAME`), or nothing in it can
start the pattern again. Each has a line in `tests/test_named_values.py` that would hang it
otherwise, and a new one needs its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import NamedTuple

# A name is taken whole: a lookahead reads it once, and no shorter one is tried after it. None but
# 2fa starts with a digit: in a table of times, 01T23 does.
_NAME = r'(?=(?P<name>(?:2[Ff][Aa]|[A-Za-z_])[\w.-]*))(?P=name)'
# A line of a file as it is, `NAME=value` or `"name": "value"`, or as an agent reads it, with its
# number.
_PLAIN_LINE = re.compile(
    r'[ \t]*(?:\d+[\t:\u2192][ \t]*)?(?:export[ \t]+)?["\']?[A-Za-z_][\w.-]*["\']?[ \t]*[:=][ \t]*'
    r'["\']?[^\s"\'`]+?["\']?(?:[ \t]*,)?[ \t]*$'
)
# The same line, or `**Name:** value`, with the sign of a diff or of `sh -x`, a number, a list's
# dash, the sign of a comment, export, ENV or ARG before it, and a comment after it.
_LINE = (
    r'[ \t]*(?:\d+[\t:\u2192-][ \t]*)?(?:[+-] +)?(?:(?:#+|//|;)[ \t]*)?'
    r'(?P<exported>(?:export|ENV|ARG)[ \t]+)?'
    rf'["\'*]{{0,2}}{_NAME}["\'*]{{0,2}}[ \t]*(?::\*+(?=[ \t])|[:=])[ \t]*(?P<quote>["\'`]?)'
    r'(?P<value>[^\s"\'`]+?)["\'`]?(?P<comma>[ \t]*,)?(?:[ \t]+(?:#|//).*)?[ \t]*$'
)
_WHOLE_LINES = (
    re.compile('^[+-]?' + _LINE, re.M),
    # After the file, or the file and the line, that grep prints, or an npm registry's address.
    re.compile(r'^(?=(?P<file>[^\s:=]+(?::(?:\d+(?:/[^\s:=]*)?:)?|-\d+-)))(?P=file)' + _LINE, re.M),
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
# In quotes. A string of JavaScript that takes in others, `user-${id}`, is no value.
_QUOTED = r'(?P<quote>["\']|`(?![^`]*\$\{))(?P<value>[^\s"\'`]+)["\'`]'
_ANYWHERE = (
    re.compile('^[<>]' + _LINE, re.M),  # the headers that `curl -v` prints
    # In JSON, in an argument, in a comparison, as a default after `||`, or after `const`, with a
    # type or without.
    re.compile(
        rf'(?<![\w-])(?:(?<!\.)|(?<=[\])]\.))["\']?{_NAME}["\']?[\])]?'
        r'(?:\??[ \t]*:[\w&.<>\[\]|\' ]{1,60}(?==)|[ \t]+string(?=[ \t]*=))?'
        rf'[ \t]*(?::=|=>|[!=]?={{1,2}}|:|\|\||\?\?)[ \t]*[bBuU]?{_QUOTED}'
    ),
    re.compile(rf'(?<![^\s"\'`?&;#,(\[{{])(?:--?)?{_BARE}'),
    # As the value of another: `--env=NAME=value`.
    re.compile(rf'(?<![^\s"\'`])(?=(?P<of>[\w-]+=))(?P=of)["\'{{]{{0,2}}{_BARE}'),
    # At the end of a line, after other words: `API key: value`. A comma or a semicolon ends a
    # declaration, `pub token: Token,`.
    re.compile(
        rf'(?<=[ \t(]){_NAME}(?:[ \t]\d+)?\*{{0,2}}[ \t]*:\*{{0,2}}[ \t]+'
        r'(?P<value>(?:[^\s"\'`()\[\]{}]|\([^\s"\'`()]*\)|\[[^\s"\'`\[\]]*\])+?)'
        r'(?<![,;])(?P<comma>[)\]}]{0,3})[ \t]*$',
        re.M,
    ),
    # A header in quotes. Without a space it is one only after its option: "token:execution".
    re.compile(
        r'(?<=["\'])(?:(?=[\w.-]+:[ \t])|(?<=-H["\'])|(?<=-H ["\'])|(?<=header ["\']))'
        rf'{_NAME}:[ \t]*(?P<value>[^\s"\'`]+)(?=["\'])'
    ),
    # The arguments of setenv, set, addHeader and others, and an option in a list of arguments.
    re.compile(
        r'(?=[aehps"\'AEHPS])'
        r'(?:(?i:add|append|env|environ\.get|header|put|set)\w{0,30}\(\s*["\']|(?P<option>["\']--?))'
        rf'{_NAME}["\'],\s*(?P<quote>["\'])(?(option)(?!-))(?P<value>[^\s"\'`]+)["\']'
    ),
    # Name and value apart: `name: DB_PASSWORD`, and `value: ...` after it or up to four lines on.
    re.compile(
        rf'(?:[Nn]ame|[Kk]ey)["\']?[ \t]*[:=][ \t]*["\']?(?:/[\w./-]*/)?{_NAME}["\']?,?[ \t]*'
        r'(?:\n\s*(?:["\']?\w+["\']?[ \t]*:[^\n]*\n\s*){0,3})?["\']?\w*[Vv]alue["\']?'
        r'[ \t]*[:=][ \t]*(?P<quote>["\']?)(?P<value>[^\s"\'`]+)'
    ),
    # A space between them: `--password VALUE`, `config NAME VALUE`, `ENV NAME VALUE` in an old
    # Dockerfile, and in the settings of Apache, nginx, Redis and `.netrc`.
    re.compile(
        r'(?=[c-])(?:(?<!\S)--|\bconfig(?:ure)?(?: +(?:set|-[\w-]+)){0,3} +)'
        rf'{_NAME} +(?P<quote>["\']?)(?P<value>[^\s"\'`-][^\s"\'`]*?)["\']?[.,;]?(?=\s|$)'
    ),
    re.compile(
        rf'^[ \t]*(?:(?:(?P<exported>ENV|SetEnv)|fastcgi_param|proxy_set_header)[ \t]+{_NAME}'
        r'|requirepass|masterauth)[ \t]+["\']?(?P<value>[^\s"\'`]+?)["\']?(?(exported)|;?)[ \t]*$',
        re.M,
    ),
    re.compile(r'\blogin\s+\S+\s+password\s+(?P<value>[^\s"\'`]+)'),
    re.compile(  # in SQL, and in a sentence
        r'(?=[ipIP])(?i:password(?=[ \t]+["\'])|\bidentified(?:[ \t]+with[ \t]+\S+)?[ \t]+(?:as|by)'
        rf'(?=[ \t]+\'))[ \t]+{_QUOTED}'
    ),
    re.compile(rf'<(?!(?i:key)>){_NAME}>(?P<value>[^\s<>"\'`]+)</'),  # an element of XML
)
# A cookie is a key whatever its name. What the browser is told about it is none.
_COOKIES = re.compile(
    r'(?=[cC-])(?:(?i:\bcookie["\']?[ \t]*[:=]|--cookie[ =])[ \t]*["\']?(?P<all>[^"\'\n]+)'
    r'|(?<!\S)-b[ \t]*["\']?(?P<given>[\w.-]+=[^"\'\n]+))'
)
_COOKIE = re.compile(
    r'(?i)(?<![\w.-])(?!(?:domain|expires|max-age|path|samesite)=)(?P<name>[\w.-]+)=(?P<value>[^\s;,]+)'
)
_COLOUR = re.compile(r'\x1b\[[\d;?]*[A-Za-z]')  # and what else a terminal is told in a text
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


def named_values(text: str) -> Iterator[NamedValue]:
    """Each name with its value in *text*. The same two can come more than once."""
    # A line can end in `\r` alone, in a progress bar, and in NUL, in a process's environment.
    text = _COLOUR.sub('', text.replace('\r', '\n').replace('\0', '\n'))
    for form in (*_WHOLE_LINES, *_ANYWHERE):
        for match in form.finditer(text):
            part = match.groupdict()
            if part.get('call'):
                continue
            name = part.get('name')  # Redis, `.netrc` and SQL have none but a word of their own
            whole_line = form in _WHOLE_LINES
            value = part['value']
            if '\\' in value and _LINE_END.fullmatch(value, value.index('\\')):
                value = value[: value.index('\\')].removesuffix(',')
            yield NamedValue(
                name=name or 'password',
                value=value,
                before=text[match.start('name') if name else match.start() : match.start('value')],
                quoted=bool(part.get('quote')),
                exported=bool(part.get('exported')),
                comma=bool(part.get('comma')) or text.startswith(')', match.end()),
                whole_line=whole_line,
                plain=form is _WHOLE_LINES[0] and _PLAIN_LINE.match(match.group()) is not None,
            )
    for header in _COOKIES.finditer(text):
        for cookie in _COOKIE.finditer(header['all'] or header['given']):
            name, value = cookie.groups()
            yield NamedValue(f'{name}_cookie_key', value, f'{name}=', *[False] * 5)
