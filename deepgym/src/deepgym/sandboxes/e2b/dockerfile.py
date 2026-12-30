"""A Dockerfile for E2B's builder. In the values of ENV and the like the builder takes PATH for its
own and every other variable for empty, so they get their values here, as Docker reads them."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import NamedTuple

# The SDK's own parser, so it reads the result as this module does.
from e2b_dockerfile_utils import DockerfileInstruction, ShellLex, parse_dockerfile_ast

from deepgym.sandboxes.e2b.image_env import KEEP_PATH, NO_GREETING
from deepgym.sandboxes.protocol import TRUSTED_PATH

_TAKE_VARIABLES = frozenset({'ADD', 'ARG', 'COPY', 'ENV', 'USER', 'WORKDIR'})
_VARIABLE = re.compile(r'\$[{\w]')
_START_FILE = re.compile(r'[/._]profile|bash_login|bashrc')
_PLATFORM = {
    'BUILDPLATFORM': 'linux/amd64',
    'BUILDOS': 'linux',
    'BUILDARCH': 'amd64',
    'BUILDVARIANT': '',
    'TARGETPLATFORM': 'linux/amd64',
    'TARGETOS': 'linux',
    'TARGETARCH': 'amd64',
    'TARGETVARIANT': '',
}
"""The arguments that Docker itself sets above FROM, as they are at E2B."""


class Dockerfile(NamedTuple):
    """What :func:`written_out` makes of a Dockerfile."""

    text: str
    env: list[str]
    """What a container gets from ENV, NAME=VALUE each, as far as it is known. If the config of the
    FROM image is not, no entry with a ``$`` is: it can name a variable of that image."""
    build_args: list[str]
    """The names that only ARG sets, which a container does not have."""
    misread: list[str]
    """The instructions in which the builder still finds a variable: one that the file does not set,
    over an image whose config is not known, or a ``$`` that Docker takes as it stands."""


class _Stage:
    """The variables of a Dockerfile's stage as Docker has them, instruction by instruction."""

    def __init__(self, escape: str, base: Iterable[str] | None) -> None:
        self._escape = escape
        self._base_known = base is not None
        self.env = dict(entry.partition('=')[::2] for entry in base or ())
        if self._base_known:
            self.env.setdefault('PATH', TRUSTED_PATH)
        self.build_args: set[str] = set()
        # What a name says, whether ENV or ARG set it last.
        self._values = dict(_PLATFORM)
        self._before_from: dict[str, str] = {}

    def begin(self) -> None:
        """At FROM: an ARG line above it counts only for one below that names it again."""
        self._before_from, self._values = self._values, dict(self.env)

    def follow(self, said: DockerfileInstruction) -> str:
        """Instruction *said* with the values. What it sets counts from the next one on."""
        if said.name == 'ENV':
            new = {self._read(k): self._read(v) for k, v in zip(said.args[::3], said.args[1::3])}
            self.env |= new
            self._values |= new
            return f'ENV {self._assigned(new)}'
        if said.name == 'ARG':
            return ' '.join(['ARG', *map(self._build_arg, said.args)])
        if said.name in ('USER', 'WORKDIR'):
            return f'{said.name} {self._quoted(self._read("".join(said.args)))}'
        return self._read(said.original, raw_quotes=True, raw_escapes=True)

    def end(self) -> list[str]:
        """One more ENV line, if a later ARG line gave a name of ENV's another value: E2B keeps the
        last one, but a container has ENV's."""
        lost = {name: value for name, value in self.env.items() if self._values[name] != value}
        return [f'ENV {self._assigned(lost)}'] if lost else []

    def _build_arg(self, word: str) -> str:
        """One word of an ARG line. The next one sees its value, unlike in an ENV line."""
        name, given, value = word.partition('=')
        self.build_args.add(name)
        if given:
            self._values[name] = self._read(value)
        elif name in self._before_from:
            self._values[name] = self._before_from[name]
        if name not in self._values:
            return word
        return self._assigned({name: self._values[name]})

    def _read(self, text: str, **raw: bool) -> str:
        unset_stays = not self._base_known
        lex = ShellLex(self._escape, env=self._values, skip_unset_env=unset_stays, **raw)
        return lex.process_word(text)

    def _assigned(self, values: Mapping[str, str]) -> str:
        return ' '.join(f'{name}={self._quoted(value)}' for name, value in values.items())

    def _quoted(self, value: str) -> str:
        special = f'"${self._escape}'
        return '"' + ''.join(self._escape + c if c in special else c for c in value) + '"'


def written_out(dockerfile: str, base: Iterable[str] | None) -> Dockerfile:
    """*dockerfile*, of one stage, with the values of its variables in place of their names. Two
    steps of :mod:`~deepgym.sandboxes.e2b.image_env` can come first: ``NO_GREETING`` if it names a
    start file of a login shell and none of its variables is left for E2B to fill in from one, and
    ``KEEP_PATH`` if a RUN line has a PATH of its own.

    Args:
        dockerfile: Its text.
        base: What the FROM image sets, NAME=VALUE each, or None if that is not known. A name that
            the file does not set stays then.

    Raises:
        ValueError: If Docker could not read it either.
    """
    ast = parse_dockerfile_ast(dockerfile)
    stage = _Stage(ast.escape_token, base)
    lines, written, misread = dockerfile.split('\n'), [], []
    done = first_step = 0
    keep_path = False
    for said in ast.instructions:
        if said.name == 'FROM':
            written += lines[done : said.end_line]
            done, first_step = said.end_line, len(written)
            stage.begin()
        elif said.name == 'RUN':
            path = stage.env.get('PATH', 'not known').split(':')
            keep_path = keep_path or not set(path) <= set(TRUSTED_PATH.split(':'))
        elif said.name in _TAKE_VARIABLES:
            text = stage.follow(said)
            # The SDK takes an argument without a value for empty.
            no_value = said.name == 'ARG' and any('=' not in word for word in said.args)
            if '$' not in said.original and not no_value:
                continue
            written += [*lines[done : said.start_line - 1], text]
            done = said.end_line - sum(doc.content.count('\n') + 1 for doc in said.heredocs)
            if _VARIABLE.search(ShellLex(ast.escape_token).process_word(text)):
                misread.append(said.original)
    written += [*lines[done:], *stage.end()]
    # Over an image that is not known, E2B's login shell fills in what is left.
    fills_in = base is None and misread
    first = [NO_GREETING] if _START_FILE.search(dockerfile) and not fills_in else []
    if keep_path:
        first.append(KEEP_PATH)
    written[first_step:first_step] = [f'RUN {step}' for step in first]
    env = [f'{name}={value}' for name, value in stage.env.items()]
    if base is None:
        env = [entry for entry in env if '$' not in entry]
    build_args = sorted(stage.build_args - stage.env.keys())
    return Dockerfile('\n'.join(written), env, build_args, misread)
