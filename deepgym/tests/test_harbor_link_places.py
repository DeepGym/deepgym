"""Where the link check (harbor/workdir_links.py) lets a link the tests reach through the work
directory lead. It runs in-process with its ROOT moved to a stand-in root laid out as a
merged-usr Debian image. Refused: a step into /proc or /dev, into a grader folder or a shared
temp folder, or out of the work directory past a missing part (unless a link in a system folder
takes it), a link with more than one name, and a link to a folder outside the work directory
and the system folders. Links to files may lead anywhere else. Folders that links lead to are
checked too; links the tests can't reach through the work directory are not."""

import os
from pathlib import Path

import pytest

from deepgym.harbor import workdir_links

GRADERS = ('/logs', '/tests', '/solution', '/opt/deepgym-harbor')
FOLDERS = ('app', 'tests', 'logs/verifier', 'opt/deepgym-harbor', 'tmp', 'var/tmp', 'dev/shm')
IMAGE = ('proc/self', 'etc', 'usr/bin', 'usr/share', 'usr/lib/x86_64-linux-gnu')


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path.resolve()
    monkeypatch.setattr(workdir_links, 'ROOT', str(root))
    for folder in (*FOLDERS, *IMAGE):
        (root / folder).mkdir(parents=True)
    (root / 'lib').symlink_to('usr/lib')
    _plant(root, 'usr/bin/python3.12', 'usr/lib/x86_64-linux-gnu/libc-2.36.so', 'app/real.txt')
    (root / 'usr/bin/python3').symlink_to('python3.12')
    (root / 'usr/lib/x86_64-linux-gnu/libc.so.6').symlink_to('libc-2.36.so')
    return root


def _plant(root: Path, *files: str) -> None:
    for file in files:
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text('')


def _link(root: Path, path: str, target: str) -> None:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).symlink_to(target)


def _refused(root: Path, folder: str = 'app', workdir: str = 'app') -> list[str]:
    """What the check refuses for root/*folder*, with paths shown from the stand-in root."""
    found = workdir_links.refused(f'{root}/{folder}', f'{root}/{workdir}', GRADERS)
    return [why.replace(f'{root}/', '/').replace(str(root), '/') for why in found]


def test_system_folders_and_files_in_a_home_folder_or_opt_stay(root: Path) -> None:
    uv = 'home/worker/.local/share/uv/python/cpython-3.12-linux'
    _plant(root, f'{uv}/bin/python3.12', 'opt/conda/bin/python')
    _link(root, f'{uv}/bin/python3', 'python3.12')
    _link(root, 'app/venv/bin/python', '/usr/bin/python3')
    _link(root, 'app/libc', '/lib/x86_64-linux-gnu/libc.so.6')  # via merged-usr /lib
    _link(root, 'app/bin', '/usr/bin')
    _link(root, 'app/.venv/bin/python', f'/{uv}/bin/python3')
    _link(root, 'app/conda', '/opt/conda/bin/python')

    assert _refused(root) == []


@pytest.mark.parametrize(
    ('target', 'place'),
    [
        ('/tmp/key', '/tmp'),
        ('/var/tmp/key', '/var/tmp'),
        ('/dev/shm/key', '/dev'),
        ('/tmp', '/tmp'),
    ],
)
def test_a_shared_temp_folder_is_refused(root: Path, target: str, place: str) -> None:
    """The tests may write there while they run."""
    _plant(root, 'tmp/key', 'var/tmp/key', 'dev/shm/key')
    _link(root, 'app/answer', target)

    assert _refused(root) == [f'/app/answer leads into {place}']


def test_a_chain_is_refused_at_its_first_step_into_a_temp_folder(root: Path) -> None:
    _plant(root, 'home/worker/real.txt')
    _link(root, 'tmp/hop', '/home/worker/real.txt')
    _link(root, 'app/answer.txt', '/tmp/hop')

    assert _refused(root) == ['/app/answer.txt leads into /tmp']


def test_a_folder_a_link_leads_to_is_checked(root: Path) -> None:
    _link(root, 'usr/share/d/answer.txt', '/tests/key.txt')
    _link(root, 'app/out', '/usr/share/d')

    expected = '/usr/share/d/answer.txt leads into /tests, reached through /app/out'
    assert _refused(root) == [expected]


def test_a_link_in_a_reached_system_folder_may_have_a_missing_target(root: Path) -> None:
    """Only root writes there, so the link and its target are the image's (a slim image drops
    the docs these name). A link there into the work directory leads inside it."""
    _link(root, 'usr/share/doc/perl/Changes.gz', 'changelog.gz')
    _link(root, 'usr/share/doc/perl/back', '/app')
    _link(root, 'etc/alternatives/pager.1.gz', '/usr/share/man/man1/more.1.gz')  # absolute
    _link(root, 'app/share', '/usr/share')
    _link(root, 'app/config', '/etc')
    _link(root, 'app/changes', '/usr/share/doc/perl/Changes.gz')

    assert _refused(root) == []


def test_a_folder_reached_by_a_link_is_looked_up_from_where_it_is(root: Path) -> None:
    """From /app/t, a lexical .. would lead to /app; from where /app/t leads, it leads to d."""
    _link(root, 'usr/share/d/e/x', '../f')
    _link(root, 'usr/share/d/f', '/tests/key.txt')
    _link(root, 'app/t', '/usr/share/d/e')

    assert _refused(root) == ['/usr/share/d/e/x leads into /tests, reached through /app/t']


@pytest.mark.parametrize(
    ('links', 'why'),
    [
        (
            {'usr/share/d/sub/answer.txt': '/tests/key.txt', 'app/out': '/usr/share/d'},
            '/usr/share/d/sub/answer.txt leads into /tests, reached through /app/out',
        ),
        (
            {
                'usr/share/x/answer.txt': '/tests/key.txt',
                'usr/share/d/e': '/usr/share/x',
                'app/out': '/usr/share/d',
            },
            '/usr/share/x/answer.txt leads into /tests, reached through /app/out',
        ),
        ({'app/.cache/answer.txt': '/tests/key.txt'}, '/app/.cache/answer.txt leads into /tests'),
        (
            {'usr/share/d/t': '/tmp', 'app/out': '/usr/share/d'},
            '/usr/share/d/t leads into /tmp, reached through /app/out',
        ),
        (
            {'usr/share/d/x': '/home/worker/y', 'home/worker/y': 'gone', 'app/out': '/usr/share/d'},
            '/usr/share/d/x leads to /home/worker/gone, part of which does not exist, reached'
            ' through /app/out',
        ),
        (
            {'usr/share/d/x': 'gone/../../../../tests/key.txt', 'app/out': '/usr/share/d'},
            '/usr/share/d/x leads into /tests, reached through /app/out',
        ),
        (
            {'usr/share/d/opt': '/opt', 'app/out': '/usr/share/d'},
            '/usr/share/d/opt leads to the folder /opt, outside the work directory and the system'
            ' folders, reached through /app/out',
        ),
    ],
    ids=[
        'in a subfolder of a reached folder',
        'past a second folder link in a reached folder',
        'in a hidden folder of the work directory',
        'into tmp from a reached folder',
        'missing past a link out of a reached folder',
        'into the tests past a missing part in a reached folder',
        'to a folder out of the system folders from a reached folder',
    ],
)
def test_every_link_the_walk_reaches_is_checked(
    root: Path, links: dict[str, str], why: str
) -> None:
    """The tests read all of it through the work directory, however deep or hidden."""
    for path, target in links.items():
        _link(root, path, target)

    assert _refused(root) == [why]


def test_a_system_link_into_proc_is_refused(root: Path) -> None:
    _link(root, 'etc/mtab', '../proc/self/mounts')
    _link(root, 'app/answer.txt', '/etc/mtab')
    _link(root, 'app/config', '/etc')

    assert _refused(root) == [
        '/app/answer.txt leads into /proc',
        '/etc/mtab leads into /proc, reached through /app/config',
    ]


def test_proc_is_refused_even_where_it_seems_to_lead_inside(root: Path) -> None:
    """Where a path in /proc leads depends on the process that reads it: never followed."""
    _link(root, 'proc/self/cwd', '/app')
    _link(root, 'app/answer.txt', '/proc/self/cwd/real.txt')

    assert _refused(root) == ['/app/answer.txt leads into /proc']


def test_a_link_with_more_than_one_name_is_refused(root: Path) -> None:
    """Its other name, here in /var/tmp, leads elsewhere from its own folder."""
    _link(root, 'var/tmp/answer.txt', '../../tests/key.txt')
    (root / 'app/q/r').mkdir(parents=True)
    os.link(root / 'var/tmp/answer.txt', root / 'app/q/r/answer.txt', follow_symlinks=False)

    assert _refused(root) == ['/app/q/r/answer.txt has 2 names']


def test_links_the_tests_cannot_reach_through_the_work_directory_are_not_checked(
    root: Path,
) -> None:
    """A CLI's own links (a subagent's output, a helper's name), and the agent's links that
    tests reading the work directory never meet: declared artifacts cover tests that do."""
    session = 'claude-1500/-app/7d1c/tasks/a1.output'
    _link(root, f'tmp/{session}', '/home/dgagent/.claude/projects/-app/7d1c/subagents/a1.jsonl')
    _link(root, 'home/dgagent/.codex/tmp/arg0/codex-arg0x/apply_patch', '/opt/deepgym-cli-1/codex')
    _link(root, 'var/tmp/answer.txt', '/tests/key.txt')

    assert _refused(root) == []


@pytest.mark.parametrize(
    ('target', 'why'),
    [
        ('/app2/key', ' leads to /app2/key, part of which does not exist'),
        ('/tmp2/key', ''),
        ('/tests2/key', ''),
        ('/proc2/key', ''),
        ('/dev2/key', ''),
        ('/usr2/key', ''),
        ('/usr2/link', ' leads to /usr2/gone, part of which does not exist'),
    ],
)
def test_a_folder_named_like_another_is_not_inside_it(root: Path, target: str, why: str) -> None:
    _plant(root, 'tmp2/key', 'tests2/key', 'proc2/key', 'dev2/key', 'usr2/key')
    _link(root, 'usr2/link', 'gone')  # not in /usr, so not the image's
    _link(root, 'app/x', target)

    assert _refused(root) == ([f'/app/x{why}'] if why else [])


@pytest.mark.parametrize(
    ('target', 'why'),
    [
        ('missing/real.txt', ''),
        ('missing/../real.txt', ''),  # lands in the work directory
        ('missing/../../home/worker/f', ' leads to /home/worker/f, part of which does not exist'),
        ('real.txt/../../usr/bin', ' leads to /usr/bin, part of which does not exist'),
        ('/home/worker/new', ' leads to /home/worker/new, part of which does not exist'),
    ],
)
def test_after_a_missing_part_the_lookup_reads_on(root: Path, target: str, why: str) -> None:
    """The kernel stops at a missing part, but a resolver that reads on (Python's realpath,
    say) lands where the rest leads; outside the work directory the tests may write it."""
    _plant(root, 'home/worker/f')
    _link(root, 'app/x', target)

    assert _refused(root) == ([f'/app/x{why}'] if why else [])


@pytest.mark.parametrize(('links', 'refused'), [(40, False), (41, True)])
def test_more_links_than_the_kernel_follows_are_refused(
    root: Path, links: int, refused: bool
) -> None:
    for step in range(links):
        _link(root, f'app/l{step}', f'l{step + 1}')
    _plant(root, f'app/l{links}')

    expected = ['/app/l0 goes through more than 40 links'] if refused else []
    assert _refused(root) == expected


def test_a_link_followed_again_further_on_is_no_loop(root: Path) -> None:
    _link(root, 'app/here', '.')
    _link(root, 'app/x', 'here/here/real.txt')

    assert _refused(root) == []


@pytest.mark.parametrize(
    ('target', 'refused'),
    [
        ('/usr/share', False),
        ('/home/worker/d', True),
        ('/run/lock/d', True),
        ('/opt/tool', True),
        ('/usr2', True),
        ('/var/www/html', True),
        ('/', True),
    ],
)
def test_a_folder_link_out_of_the_work_directory_must_lead_into_a_system_folder(
    root: Path, target: str, refused: bool
) -> None:
    """A path the tests take on from that folder goes on from where it really is, so only root
    may write there and in the folders above it (here a home folder holds a link beside it)."""
    for folder in ('home/worker/d', 'run/lock/d', 'opt/tool', 'usr2', 'var/www/html'):
        (root / folder).mkdir(parents=True)
    _link(root, 'home/worker/answer.txt', '/tests/key.txt')
    _link(root, 'app/build', target)

    outside = 'outside the work directory and the system folders'
    expected = [f'/app/build leads to the folder {target}, {outside}'] if refused else []
    assert _refused(root) == expected


OUTPUTS = 'logs/artifacts'


@pytest.mark.parametrize(
    ('target', 'why'),
    [
        ('/app/out', None),
        ('/app', None),
        ('../../app/real.txt', None),
        ('/app/not/there', None),  # as inside the work directory
        ('/logs/artifacts/v1', None),
        ('/app/../tests/key', '/tests'),
        ('/app/leak', '/tests'),
        ('/app/leak/key', '/tests'),
        ('/app/round/verifier/reward.txt', '/logs'),
        ('/logs/verifier', '/logs'),
        ('/solution/solve.sh', '/solution'),
    ],
)
def test_a_link_in_the_folder_for_outputs_may_lead_into_the_work_directory(
    root: Path, target: str, why: str | None
) -> None:
    """Each step counts, so not through it to a grader's folder."""
    (root / 'app/out').mkdir()
    _link(root, 'app/leak', '/tests')
    _link(root, 'app/round', '../logs')
    _link(root, f'{OUTPUTS}/result', target)

    found = _refused(root, OUTPUTS)

    assert found == ([f'/{OUTPUTS}/result leads into {why}'] if why else [])


def test_a_link_from_the_work_directory_to_the_folder_for_outputs_is_refused(root: Path) -> None:
    """The tests write there, too."""
    _plant(root, f'{OUTPUTS}/report.json')
    _link(root, 'app/answer.json', f'/{OUTPUTS}/report.json')

    assert _refused(root) == ['/app/answer.json leads into /logs']


def test_a_work_directory_in_a_shared_temp_folder_is_no_place_for_such_a_link(root: Path) -> None:
    _link(root, f'{OUTPUTS}/result', '/tmp/key')

    assert _refused(root, OUTPUTS, 'tmp') == [f'/{OUTPUTS}/result leads into /tmp']


def test_the_folder_for_outputs_leads_to_no_other_folder_of_the_agents(root: Path) -> None:
    (root / 'home/worker/results').mkdir(parents=True)
    _link(root, f'{OUTPUTS}/result', '/home/worker/results')

    (found,) = _refused(root, OUTPUTS)
    assert found.startswith(f'/{OUTPUTS}/result leads to the folder /home/worker/results, outside ')
