"""E2B's builder does not read a Dockerfile's variables as Docker does, so it gets their values."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deepgym.sandboxes.protocol import TRUSTED_PATH
from tests.e2b_image_support import stub_registry  # noqa: F401

if TYPE_CHECKING:
    from deepgym.sandboxes.e2b.dockerfile import Dockerfile

pytestmark = pytest.mark.usefixtures('registry')  # with it comes a stand-in for E2B's SDK

_BASE = (f'PATH={TRUSTED_PATH}', 'LANG=C.UTF-8')


def _written(body: str, base: tuple[str, ...] | None = _BASE) -> Dockerfile:
    """The Dockerfile with *body* below FROM, as E2B gets it, and its text without FROM."""
    from deepgym.sandboxes.e2b.dockerfile import written_out

    written = written_out(f'FROM base\n{body}', base)
    assert written.text.startswith('FROM base\n')
    return written._replace(text=written.text.removeprefix('FROM base\n'))


@pytest.mark.parametrize(
    ('body', 'read'),
    [
        ('ENV A=old\nENV A=1 B=$A', 'ENV A=old\nENV A="1" B="old"'),
        ('ENV PATH="/opt/bin:${PATH}"', f'ENV PATH="/opt/bin:{TRUSTED_PATH}"'),
        ('ENV A=${X:-x}${LANG:+y} B=$X', 'ENV A="xy" B=""'),
        ('ENV A \'$LANG\' "$LANG"', 'ENV A="\\$LANG C.UTF-8"'),
        ('ENV A=1 \\\n  # why\n  B=$LANG\nRUN make', 'ENV A="1" B="C.UTF-8"\nRUN make'),
        ('ENV S=src D="a b"\nCOPY $S/ "/$D/"', 'ENV S=src D="a b"\nCOPY src/ "/a b/"'),
        ('COPY <<EOF /$LANG\n$LANG\nEOF\nRUN make', 'COPY <<EOF /C.UTF-8\n$LANG\nEOF\nRUN make'),
        ('USER $LANG\nWORKDIR /w/$LANG', 'USER "C.UTF-8"\nWORKDIR "/w/C.UTF-8"'),
        ('RUN  echo $LANG \\\n  "$X"\nCMD $X\n', 'RUN  echo $LANG \\\n  "$X"\nCMD $X\n'),
        ('# escape\nENV A="\\"$LANG\\\\"', '# escape\nENV A="\\"C.UTF-8\\\\"'),
    ],
    ids=[
        'before the line',
        'PATH',
        'forms',
        'old',
        'comment',
        'copy',
        'heredoc',
        'user',
        'run',
        'quotes',
    ],
)
def test_a_line_has_the_value_that_docker_reads(body: str, read: str) -> None:
    assert _written(body).text == read


def test_a_build_argument_counts_below_its_line_and_is_not_the_images() -> None:
    from deepgym.sandboxes.e2b.dockerfile import written_out

    dockerfile = 'ARG V=3\nFROM base\nENV A=$V\nARG V W=$V\nENV B=$V$W\n'

    written = written_out(dockerfile, _BASE)

    assert written.text == 'ARG V=3\nFROM base\nENV A=""\nARG V="3" W="3"\nENV B="33"\n'
    assert written.build_args == ['V', 'W']


def test_an_argument_without_a_value_has_the_one_that_docker_gives_it() -> None:
    written = _written('ENV V=1\nARG V LANG TARGETARCH TARGETPLATFORM OTHER\nRUN make $V')

    line = 'ARG V="1" LANG="C.UTF-8" TARGETARCH="amd64" TARGETPLATFORM="linux/amd64" OTHER'
    assert written.text == f'ENV V=1\n{line}\nRUN make $V'
    assert written.build_args == ['OTHER', 'TARGETARCH', 'TARGETPLATFORM']


def test_a_container_has_envs_value_and_a_later_line_the_build_arguments() -> None:
    written = _written('ENV V=1\nARG V=2\nWORKDIR /w/$V')

    assert written.text == 'ENV V=1\nARG V=2\nWORKDIR "/w/2"\nENV V="1"'
    assert written.env == [*_BASE, 'V=1']
    assert written.build_args == []


@pytest.mark.parametrize('line', ["ENV A='$LANG'", 'ENV A=\\$LANG', 'COPY a "/\\$LANG/"'])
def test_a_dollar_that_docker_takes_as_it_stands_is_named(line: str) -> None:
    assert _written(f'ENV B=$LANG\n{line}').misread == [line]


def test_a_container_has_a_dollar_as_docker_reads_it() -> None:
    written = _written("ENV A='$LANG' B=\\$LANG C=$LANG")

    assert written.env == [*_BASE, 'A=$LANG', 'B=$LANG', 'C=C.UTF-8']


def test_what_a_base_that_is_not_known_may_set_stays_and_is_named() -> None:
    lines = ['ENV A=1', 'ENV PATH=/opt/$A/bin:$PATH', 'ENV ${X}=1', 'WORKDIR /w/$A']

    written = _written('\n'.join(lines), base=None)

    assert written.text == 'ENV A=1\nENV PATH="/opt/1/bin:\\$PATH"\nENV ${X}="1"\nWORKDIR "/w/1"'
    assert written.env == ['A=1']
    assert written.misread == lines[1:3]


@pytest.mark.parametrize(
    ('base', 'body', 'kept'),
    [
        (_BASE, 'RUN make', False),
        (_BASE, 'RUN make\nENV PATH=/opt/venv/bin:$PATH', False),
        (_BASE, 'ENV PATH=/opt/venv/bin:$PATH\nRUN pip install six', True),
        (('PATH=/usr/local/go/bin:/usr/bin',), 'RUN go build', True),
        ((), 'RUN make', False),
        (None, 'RUN make', True),
    ],
    ids=['usual', 'after the last step', 'a venv', "the base's", 'none', 'not known'],
)
def test_a_step_gets_a_path_of_the_images_own(
    base: tuple[str, ...] | None, body: str, kept: bool
) -> None:
    assert _written(body, base).text.startswith('RUN mkdir -p /etc/profile.d') is kept


@pytest.mark.parametrize(
    ('line', 'first'),
    [
        ("RUN echo 'echo Hello' > /etc/profile.d/hello.sh", True),
        ('RUN echo "echo Hello" >> ~/.bashrc', True),
        ('RUN echo "echo Hello" >> ~/.profile', True),
        ('COPY files/.bash_profile /root/', True),
        ('COPY hello.sh /root/.bash_login', True),
        ("ENV A='$LANG'\nCOPY .bashrc /root/", True),
        ('RUN cargo build --profile dev', False),
    ],
)
def test_a_greeting_can_come_from_any_line_that_names_a_start_file(line: str, first: bool) -> None:
    """So the step that keeps it out of the values comes above all, even the one for PATH."""
    from deepgym.sandboxes.e2b.image_env import KEEP_PATH, NO_GREETING

    body = f'ENV PATH=/opt/bin\n{line}\nWORKDIR /app\nRUN make'
    steps = [NO_GREETING, KEEP_PATH] if first else [KEEP_PATH]

    text = _written(body).text

    assert text.split('\n')[: len(steps) + 1] == [*(f'RUN {step}' for step in steps), body[:17]]


@pytest.mark.parametrize(
    'line',
    [
        'ENV PATH=/opt/bin:$PATH',
        'ARG A=${PATH:-/opt/bin}',
        'WORKDIR $HOME/app',
        'USER ${NAME:-root}',
        'COPY app $HOME/',
    ],
)
def test_the_start_files_give_a_variable_of_an_image_that_is_not_known(line: str) -> None:
    """E2B reads it from a login shell. So there they stay, unless the file itself sets it above."""
    from deepgym.sandboxes.e2b.image_env import NO_GREETING

    greets = f"RUN echo 'echo Hello' > /etc/profile.d/hello.sh\n{line}"
    known = f'ENV PATH=/bin HOME=/root NAME=me\n{greets}'

    texts = [_written(greets, None).text, _written(known, None).text, _written(greets).text]

    assert [text.startswith(f'RUN {NO_GREETING}\n') for text in texts] == [False, True, True]
