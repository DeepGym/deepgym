/** The builds list: its rows and pager, the empty list, a failed load or refresh, and opening a build. */

import { afterEach, beforeEach, expect, jest, spyOn, test } from 'bun:test';
import { act } from 'react';
import { cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import {
  buildPage,
  CRASHED,
  FAILED,
  INCONCLUSIVE,
  INTERRUPTED,
  PASSED,
  RUNNING,
  summary,
  UNCOVERED,
} from './fixtures';
import { buildRow, page, tableBody, tableLoading } from './test-kit';
import type { BuildPage, BuildSummary } from './types';

// After the navigation mock, so the page gets the recording router.
const { BuildsPage } = await import('./builds-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/builds/'));

/** What each cell of build `id`'s row says, in column order. */
const cells = (id: string) => [...(buildRow(id)?.children ?? [])].map((cell) => cell.textContent);

/** The first 8 characters of a build's id: what a row shows of it. */
const short = (build: BuildSummary) => build.id.slice(0, 8);

const alerts = () => [...document.querySelectorAll('[role="alert"]')].map((alert) => alert.textContent);

const locked = () => Response.json({ detail: 'the build store is locked' }, { status: 503 });

test('each build is a row: gym and id, status in words, source, agent, when it started and how long it took', async () => {
  spyOn(Date, 'now').mockReturnValue(Date.parse('2026-12-02T12:30:00Z'));
  fakeFetch(() => Response.json(buildPage()));
  await render(<BuildsPage />);
  await settle();

  const shown: [BuildSummary, string, ...string[]][] = [
    // A build has no gym name until its agent has exited and left one.
    [RUNNING, 'No gym yet', 'running', 'Codex', '2 min. ago', '-'],
    [PASSED, 'invoice_total', 'gate passed', 'Claude Code', '27 min. ago', '6m 32s'],
    [FAILED, 'invoice_total', 'gate failed', 'Claude Code', '1 hr. ago', '11m 47s'],
    [INCONCLUSIVE, 'invoice_total', 'gate inconclusive', 'Codex', '2 hr. ago', '7m 32s'],
    // The build that needs a review is the same status in the list: the reason is on its page.
    [UNCOVERED, 'account_totals', 'gate inconclusive', 'Claude Code', '2 hr. ago', '4m 28s'],
    [CRASHED, 'No gym to check', 'agent crashed', 'Codex', '2 hr. ago', '19.0s'],
    [INTERRUPTED, 'No gym to check', 'interrupted', 'Claude Code', '3 hr. ago', '1m 24s'],
  ];
  for (const [build, gym, status, ...words] of shown) {
    // A gym's name is followed by a space; the words that stand in for one are set apart by a gap.
    const named = build.gym ? `${gym} ${short(build)}` : `${gym}${short(build)}`;
    expect(cells(build.id)).toEqual([named, status, build.source, ...words]);
  }
  // A source may be clipped to fit, so the whole of it is in its title. It is cut from its start,
  // where sources share a folder, so the end that tells them apart shows: the box runs right to
  // left and the path inside it left to right.
  const source = buildRow(RUNNING.id)?.querySelector(`[title="${RUNNING.source}"]`);
  expect(source?.textContent).toBe(RUNNING.source);
  expect([source?.getAttribute('dir'), source?.firstElementChild?.getAttribute('dir')]).toEqual([
    'rtl',
    'ltr',
  ]);
  // A table short of room keeps the gym and the status: only the columns after them leave it.
  const leaves = [...(buildRow(PASSED.id)?.children ?? [])].map(
    (cell) => [...cell.classList].find((name) => name.endsWith(':hidden')) ?? null,
  );
  const below40 = '@max-[40rem]:hidden';
  expect(leaves).toEqual([null, null, '@max-[56rem]:hidden', below40, below40, below40]);
  // The top bar holds no command to copy: a phone's bar has room for one short button. The command
  // is the empty list's one line, and each build's page has its own.
  expect(page()).not.toContain('deepgym build <source>');
  expect(document.querySelector('button[aria-label="Copy command"]')).toBeNull();
});

test('a build without a gym says so, then its id: 8 characters, the whole id in the title and on a copy button', async () => {
  const copied: string[] = [];
  spyOn(navigator.clipboard, 'writeText').mockImplementation(async (text: string) => {
    copied.push(text);
  });
  fakeFetch(() => Response.json(buildPage([RUNNING, CRASHED, PASSED])));
  await render(<BuildsPage />);
  await settle();

  // The words and the id are two parts of one line, set apart by a gap.
  expect(cells(RUNNING.id)[0]).toBe(`No gym yet${short(RUNNING)}`);
  const id = buildRow(RUNNING.id)?.querySelector(`[title="${RUNNING.id}"]`);
  expect(id?.textContent).toBe(short(RUNNING));
  expect(cells(CRASHED.id)[0]).toBe(`No gym to check${short(CRASHED)}`);
  // The id is this row's name: where the cell is too narrow, the words are cut and the id stays
  // whole. The cut words are whole in their title.
  const words = buildRow(RUNNING.id)?.querySelector('[title="No gym yet"]');
  expect(words?.textContent).toBe('No gym yet');
  expect(words?.classList.contains('truncate')).toBe(true);
  expect(id?.closest('.shrink-0')).not.toBeNull();

  // A row named by its id alone has the whole id on a button, which is how a touch screen reaches
  // it. Pressing the button copies and does not open the build.
  await click(buildRow(RUNNING.id)?.querySelector('button[aria-label="Copy build id"]'));
  expect(copied).toEqual([RUNNING.id]);
  expect(navigation.router.push.mock.calls).toEqual([]);
  // A build with a gym is named by it: no button.
  expect(buildRow(PASSED.id)?.querySelector('button')).toBeNull();
});

test('the pager asks for the next 25 builds', async () => {
  const newest = Array.from({ length: 25 }, (_, index) => ({ ...summary(PASSED), id: `new${index}` }));
  const oldest = { ...summary(FAILED), id: 'oldest' };
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    const builds = url.includes('offset=25') ? [oldest] : newest;
    return Response.json({ ...buildPage([...newest, oldest]), builds } satisfies BuildPage);
  });
  await render(<BuildsPage />);
  await settle();
  expect(buildRow('new0')).not.toBeNull();
  expect(buildRow('oldest')).toBeNull();

  await click(document.querySelector('button[aria-label="Page 2"]'));

  expect(requested).toEqual(['/api/builds?offset=0&limit=25', '/api/builds?offset=25&limit=25']);
  expect(cells('oldest')[0]).toBe('invoice_total oldest');
  expect(buildRow('new0')).toBeNull();
});

test('an empty list is one line that says how to start a build, and only once the answer is in', async () => {
  const command = 'deepgym build <source> --agent claude';
  const held = fakeFetch();
  await render(<BuildsPage />);
  expect(tableLoading()).toBe('Loading builds');
  expect(page()).not.toContain('No builds yet');

  await held[0].reply(Response.json(buildPage([])));
  // No table of nothing: the line stands alone, and the command is on the page once.
  expect(document.querySelector('table')).toBeNull();
  expect(page()).toContain(`No builds yetStart one with ${command}`);
  expect(page().split(command)).toHaveLength(2);
});

test('a first load that fails says why where the rows would be, once', async () => {
  fakeFetch(locked);
  await render(<BuildsPage />);
  await settle();

  expect(tableBody()).toBe('Could not load buildsthe build store is locked');
  expect(alerts()).toHaveLength(1);
});

test('a refresh that fails keeps the rows and says they are the last ones loaded, until one works', async () => {
  jest.useFakeTimers();
  let up = true;
  fakeFetch(() => (up ? Response.json(buildPage()) : locked()));
  await render(<BuildsPage />);
  await settle();

  const stale = 'Could not refresh builds, so the page shows what loaded last: the build store is locked';

  up = false;
  await act(async () => jest.advanceTimersByTime(2500));
  await settle();
  // Said once, above the rows, which stay as they loaded.
  expect(alerts()).toEqual([stale]);
  expect(cells(PASSED.id)[2]).toBe(PASSED.source);

  up = true;
  await act(async () => jest.advanceTimersByTime(2500));
  await settle();
  expect(page()).not.toContain(stale);
  expect(cells(PASSED.id)[2]).toBe(PASSED.source);
});

test('an agent the list does not know is named as sent', async () => {
  const other = { ...summary(PASSED), id: 'other001', agent: 'gemini' };
  fakeFetch(() => Response.json({ builds: [other], total: 1 }));
  await render(<BuildsPage />);
  await settle();

  expect(cells(other.id)[3]).toBe('gemini');
});

test('a row opens the build as its own page', async () => {
  fakeFetch(() => Response.json(buildPage()));
  await render(<BuildsPage />);
  await settle();

  await click(buildRow(FAILED.id));

  expect(navigation.router.push.mock.calls).toEqual([[`/builds/detail/?id=${FAILED.id}`]]);
});
