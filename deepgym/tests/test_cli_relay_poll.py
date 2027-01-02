"""The host relay's part of a poll, run on this machine's disk: what it claims, names and
deletes, and that it does the same when it runs twice, as after the sandbox provider lost it."""

from pathlib import Path

from deepgym import cli_runtime
from deepgym.cli_host_login import HostRelay
from deepgym.cli_relay import Forwarder
from deepgym.cli_relay_poll import polling
from tests.cli_relay_stand_ins import HOST_KEY, Local, polled
from tests.test_cli_runtime import _Shell


def _run(folder: Path, part: str) -> dict:
    """What the relay's part of a poll, *part*, answers on the run in *folder*."""
    return cli_runtime._poll(_Shell(), str(folder), 0, part)['relay']


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def test_a_poll_claims_only_what_the_host_has_room_for(tmp_path) -> None:
    relay = tmp_path / 'relay'
    relay.mkdir()
    for number, size in ((0, 10), (1, 10), (2, 50)):
        (relay / f'{number}.request').write_bytes(b'x' * size)
    (relay / '3.refused').write_text('{"request": "GET / HTTP/1.1"}')
    # Room for one: the next waits, and the run records that one had to.
    found = _run(tmp_path, polling(1, 1000, [], [], []))
    assert found['claimed'] == [['0', 10]] and found['full']
    assert found['refused'] == [['3', '{"request": "GET / HTTP/1.1"}']]
    # Bytes left for one of 10 but not the 50 after it, which waits and holds back the rest.
    found = _run(tmp_path, polling(5, 25, ['3'], [], ['0']))
    assert found['claimed'] == [['1', 10]] and found['full'] and found['refused'] == []
    assert _names(relay) == ['0.taken', '1.taken', '2.request']
    found = _run(tmp_path, polling(5, 50, [], [], ['0', '1']))
    assert found['claimed'] == [['2', 50]] and not found['full']


def test_a_poll_names_what_the_sandbox_side_marked_and_sweeps_what_is_done(tmp_path) -> None:
    relay = tmp_path / 'relay'
    relay.mkdir()
    for name in ('4.gone', '4.2', '4.3', '5.failed', '6.0'):
        (relay / name).write_bytes(b'')
    found = _run(tmp_path, polling(0, 0, [], [], []))
    assert (found['gone'], found['failed']) == (['4'], ['5'])
    _run(tmp_path, polling(0, 0, ['4'], [], []))  # the frames its CLI left unread go too
    assert _names(relay) == ['5.failed', '6.0']


def test_a_poll_run_twice_does_the_same(tmp_path) -> None:
    # The sandbox provider can lose a poll after it ran; the host then sends it again.
    relay = tmp_path / 'relay'
    relay.mkdir()
    (relay / '0.taken').write_bytes(b'held')  # a request on its way through the host
    (relay / '1.taken').write_bytes(b'read')  # one the host has read
    (relay / '2.taken').write_bytes(b'lost')  # one a poll whose answer was lost claimed
    (relay / '3.request').write_bytes(b'new')
    for name in ('4.request', '4.gone', '5.failed'):  # 4's CLI hung up before it was claimed
        (relay / name).write_bytes(b'')
    (relay / '6.refused').write_text('{"request": "GET / HTTP/1.1"}')
    part = polling(5, 1000, [], ['1'], ['0'])
    first = _run(tmp_path, part)
    assert first == _run(tmp_path, part)
    assert first['claimed'] == [['2', 4], ['3', 3]]
    assert (first['gone'], first['failed']) == (['4'], ['5'])
    assert first['refused'] == [['6', '{"request": "GET / HTTP/1.1"}']]
    assert _names(relay) == [
        '0.taken',
        '2.taken',
        '3.taken',
        '4.gone',
        '4.request',
        '5.failed',
        '6.refused',
    ]


def test_a_poll_that_was_stopped_while_it_deleted_can_run_again(tmp_path) -> None:
    # A request on the disk lies outside the relay's folder, with a link to it.
    for name in ('relay', 'requests'):
        (tmp_path / name).mkdir()
    (tmp_path / 'relay' / '0.taken').symlink_to(tmp_path / 'requests' / '0')  # which is gone
    (tmp_path / 'relay' / '1.request').write_bytes(b'new')
    assert _run(tmp_path, polling(5, 1000, [], ['0'], []))['claimed'] == [['1', 3]]
    assert _names(tmp_path / 'relay') == ['1.taken']


def test_a_poll_claims_lost_requests_in_number_order_and_none_whose_cli_hung_up(
    tmp_path,
) -> None:
    relay = tmp_path / 'relay'
    relay.mkdir()
    for name in ('1.taken', '1.gone'):  # claimed by a poll whose answer was lost, then gone
        (relay / name).write_bytes(b'')
    (relay / '2.request').write_bytes(b'new')  # a long request, filed after 5
    (relay / '5.taken').write_bytes(b'lost')  # claimed by a poll whose answer was lost
    found = _run(tmp_path, polling(1, 1000, [], [], []))
    assert found['claimed'] == [['2', 3]] and found['full'] and found['gone'] == ['1']
    found = _run(tmp_path, polling(5, 1000, [], [], ['2']))
    assert found['claimed'] == [['5', 4]] and not found['full']


def test_a_refusal_is_logged_once_and_then_its_record_is_deleted(tmp_path, caplog) -> None:
    # A poll leaves a refusal's record in place, in case its answer is lost; the host's next
    # poll, here the last one as the run ends, deletes it once the host has logged it.
    record = '{"request": "GET / HTTP/1.1"}'
    (tmp_path / 'relay').mkdir()
    (tmp_path / 'relay' / '3.refused').write_text(record)
    relay = HostRelay('anthropic', 'http://127.0.0.1:1', {'x-api-key': HOST_KEY}, {}, (), None)
    forwarder = Forwarder(relay, Local(), str(tmp_path), {'env': {}})
    forwarder.take(polled(refused=[['3', record]]))
    forwarder.close()
    assert caplog.messages.count(f'The relay refused a request: {record}') == 1
    assert _names(tmp_path / 'relay') == []
