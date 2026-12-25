"""A run of QA over many gyms ends once the sandbox provider does not work. What one gym names, such
as an image that a registry refuses, ends none."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from deepgym.core import DeepGym
from deepgym.exceptions import SandboxError, SandboxUnreachableError
from deepgym.factory.scaffold import scaffold
from deepgym.models import Environment
from deepgym.qa.report import read_report
from deepgym.sandboxes import Sandbox
from tests.provider_outages import (  # noqa: F401
    DOWN,
    NO_REGISTRY,
    SAID,
    Provider,
    client_error,
    provider_fixture,
    qa,
    reports_fixture,
)


@pytest.mark.parametrize(
    ('after', 'judged', 'unrun'),
    [
        (0, 'a', 'b, c, d (3)'),
        (10, 'a b', 'c, d (2)'),  # at the reference of the second
        (17, 'a b', 'c, d (2)'),  # at one of its attacks
        (30, 'a b c d', ''),  # at the last
    ],
)
@pytest.mark.parametrize('flags', [[], ['--json']], ids=['table', 'json'])
def test_a_provider_that_does_not_work_ends_the_run(
    tmp_path: Path,
    reports: Path,
    provider: Provider,
    capsys: pytest.CaptureFixture[str],
    after: int,
    judged: str,
    unrun: str,
    flags: list[str],
) -> None:
    gyms = [scaffold(name, 'function', tmp_path) for name in 'abcd']
    provider.fails, provider.after = DOWN, after

    assert qa(*gyms, *flags) == 2

    names = [path.name.partition('-')[0] for path in sorted(reports.glob('*.json'))]
    assert names == judged.split() and provider.asked == 1
    printed = capsys.readouterr()
    told = printed.err if flags else printed.out  # --json keeps stdout to the reports
    assert ('Not run' in told) is bool(unrun)
    if unrun:
        *names, count = unrun.replace(',', '').split()
        line = next(line for line in told.splitlines() if line.startswith('Not run'))
        paths = ', '.join(str(tmp_path / name) for name in names)
        assert line.endswith(f'the sandbox provider does not work: {paths} {count}')


def _answered(url: str, status: int) -> httpx.HTTPStatusError:
    request = httpx.Request('GET', url)
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(f'{status} from {url}', request=request, response=response)


def _registry(url: str, status: int) -> SandboxError:
    """How DeepGym words a registry's refusal of an image."""
    refused = SandboxError('Could not resolve public image team/tool for E2B')
    refused.__cause__ = _answered(url, status)
    return refused


_THE_GYMS: dict[str, Callable[[pytest.MonkeyPatch], Exception]] = {
    'an image Docker Hub does not have': lambda _: _registry('https://auth.docker.io/token', 401),
    'an image GHCR keeps private': lambda _: _registry('https://ghcr.io/v2/team/tool', 403),
    'a template of another account': lambda patch: client_error(
        patch, 'e2b.exceptions', 'SandboxException', '403: no access to the template'
    ),
    'a template that does not exist': lambda patch: client_error(
        patch, 'e2b.exceptions', 'NotFoundException', '404: no such template'
    ),
    'an image Modal may not use': lambda patch: client_error(
        patch, 'modal.exception', 'PermissionDeniedError'
    ),
    'an image that is slow to start': lambda _: SandboxError('Container did not start within 300s'),
    'a dataset that needs a login': lambda _: _answered('https://data.example.com/x', 401),
}
"""Failures of something that a gym names. For training, some count as the provider's."""


@pytest.mark.parametrize('error', _THE_GYMS.values(), ids=_THE_GYMS)
def test_what_a_gym_names_ends_no_run(
    error: Callable[[pytest.MonkeyPatch], Exception],
    tmp_path: Path,
    reports: Path,
    provider: Provider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The provider works, so each is judged, and the report of one that is not says why."""
    gyms = [scaffold(name, 'function', tmp_path) for name in 'abc']
    assert qa(*gyms) == 0
    refused = error(monkeypatch)
    provider.asked, provider.gyms = 0, {'a': [refused] * 100, 'b': [refused] * 100}

    assert qa(*gyms) == 2

    saved = [read_report(path) for path in sorted(reports.glob('*.json'))]
    assert [report and report.status for report in saved] == ['inconclusive'] * 2 + ['pass']
    # Before the second try and after it, for each of the two.
    assert provider.asked == 4 and all(report and report.outage is None for report in saved)
    first = saved[0] and saved[0].checks[0].reason
    assert first and first.removeprefix('Unexpected error: ') == str(refused).splitlines()[0]
    assert 'Not run' not in capsys.readouterr().out


@pytest.mark.parametrize('names', ['ab', 'abcde'])
def test_nor_does_the_registry_of_our_own_image(
    names: str,
    tmp_path: Path,
    reports: Path,
    provider: Provider,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A gym without an image runs on it, and so does the plain sandbox. Docker works, and the
    images of the others are at hand."""
    gyms = [scaffold(name, 'function', tmp_path) for name in names]
    assert qa(*gyms) == 0
    provider.gyms = {'a': [NO_REGISTRY] * 100}

    def try_provider(dg: DeepGym, env: object) -> None:
        raise NO_REGISTRY

    monkeypatch.setattr(DeepGym, 'try_provider', try_provider)
    capsys.readouterr()

    assert qa(*gyms) == 2

    saved = [read_report(path) for path in sorted(reports.glob('*.json'))]
    outages = [report and report.outage and report.outage.why for report in saved]
    assert outages == [str(NO_REGISTRY), *[None] * (len(gyms) - 1)]
    told = capsys.readouterr().out
    assert 'Not run' not in told and told.count('Report kept') == 1


class _Plain:
    """A sandbox whose command ends as told. It notes that it was deleted."""

    def __init__(self, ends: int | Exception) -> None:
        self.ends, self.deleted = ends, False

    def exec(self, command: str, *, timeout: float) -> object:
        if isinstance(self.ends, Exception):
            raise self.ends
        return type('Ran', (), {'exit_code': self.ends, 'output': 'no such program'})()

    def delete(self) -> None:
        self.deleted = True


@pytest.mark.parametrize('mode', ['e2b', 'modal', 'daytona', 'docker'])
@pytest.mark.parametrize(
    ('ends', 'said'), [(0, None), (127, 'ran no command: no such program'), (DOWN, SAID)]
)
def test_a_provider_works_if_a_plain_sandbox_runs_a_command(
    mode: str, ends: int | Exception, said: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, asked = _Plain(ends), []

    def give(*args: object, **options: object) -> Sandbox:
        asked.append((args, options))
        return box

    monkeypatch.setattr('deepgym.core.check_provider', lambda name: None)
    monkeypatch.setattr('deepgym.core.sandbox_class', lambda name: give)
    monkeypatch.setattr('deepgym.core.DaytonaSandbox', give)
    monkeypatch.setattr(DeepGym, '_init_daytona', staticmethod(lambda *config: 'its client'))
    dg = DeepGym(mode=mode)

    # On Docker a gym without an image of its own runs on the plain sandbox's.
    env = Environment(
        task='t', verifier_code='return 1.0', image=None if mode == 'docker' else 'team/tool'
    )

    if said is None:
        dg.try_provider(env)
    else:
        with pytest.raises(SandboxError, match=said):
            dg.try_provider(env)

    ((args, options),) = asked
    assert box.deleted
    # Nothing of a gym's: Daytona has a snapshot of its own, the others a default image.
    if mode == 'daytona':
        assert args[0] == 'its client' and not args[1].image and not args[1].snapshot
    else:
        assert not args and options == ({'lifetime_s': 120} if mode == 'e2b' else {})


@pytest.mark.parametrize(('mode', 'named'), [('docker', 'docker'), ('apple', 'container')])
def test_for_a_gym_with_an_image_a_container_cli_works_if_its_daemon_answers(
    mode: str, named: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The image may be on this machine, and DeepGym's own not."""
    from deepgym.sandboxes import sandbox_class

    env = Environment(task='t', verifier_code='return 1.0', image='team/tool')

    monkeypatch.setattr('deepgym.core.check_provider', lambda name: None)
    dg = DeepGym(mode=mode)
    for answers in (True, False):
        monkeypatch.setattr(sandbox_class(mode), 'available', classmethod(lambda _: answers))
        if answers:
            dg.try_provider(env)
        else:
            with pytest.raises(SandboxUnreachableError, match=f'^{named} does not answer$'):
                dg.try_provider(env)
