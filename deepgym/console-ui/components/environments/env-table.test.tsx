import { afterEach, beforeEach, expect, test } from 'bun:test';
import { act } from 'react';
import { cleanup, click, columnHead, render, row, rowCells, rowText, settle } from '@/test/dom';
import { REPORT, rowIds, serve, TRACES } from '@/test/environments-page';
import { navigation } from '@/test/navigation';
import { check, report, UNPROBED } from '@/test/qa';
import { env } from '@/test/runs-page';
import { row as trace } from '@/test/traces';

// The table's rows as the page builds them: each environment with its QA report and its attempts.
const { EnvironmentsPage } = await import('./environments-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/environments/'));

test('a row shows its QA gate, its newest judged score with who made it, and its sample trace', async () => {
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  const coin = row('coin_change');
  // The newest judged agent run: never the newer console run of the reference.
  expect(coin?.textContent).toContain('0.25');
  expect(coin?.textContent).toContain('Qwen/Qwen3-8B');
  expect(coin?.textContent).not.toContain('reference solution');
  expect(coin?.querySelector('[title^="Shortcut answer must earn nothing: failed"]')).not.toBeNull();
  // Next drops the trailing slash outside the static build.
  expect(coin?.querySelector('a')?.getAttribute('href')).toMatch(/^\/traces\/detail\/?\?id=t0$/);
});

test('the last judged run says pass or fail beside its score, however high a failed score is', async () => {
  const last = (environment: string, fields: Parameters<typeof trace>[1]) =>
    trace(environment, { environment, started_at: '2026-12-02T00:00:00Z', ...fields });
  const traces = [
    last('todo_list', { score: 0.92, passed: false, error_type: 'timeout' }),
    last('signup_form', { score: 1, passed: true }),
    trace('unjudged', {
      environment: 'signup_form',
      started_at: '2026-12-03T00:00:00Z',
      ...{ score: 0, passed: false, has_verdict: false, error_type: 'sandbox_error' },
    }),
  ];
  serve({ '/api/trace-files': () => Response.json({ ...TRACES, traces: [...traces, ...TRACES.traces] }) });
  await render(<EnvironmentsPage />);
  await settle();

  // Its reason is on the run's own page; here it would take the room of the environment's name.
  expect(rowText('todo_list')).toContain('fail0.92');
  expect(rowText('signup_form')).toContain('pass1.00');
});

test('a run without a verdict is never shown as a score, and an untried environment says so', async () => {
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  const signup = rowText('signup_form');
  expect(signup).toContain('no verdict');
  expect(signup).toContain('2 runs, none judged');
  expect(signup).not.toContain('0.00');
  expect(signup).toContain('not checked');
  expect(rowText('todo_list')).toContain('not yet run');
  expect(rowText('todo_list')).toContain('skip');
  expect(rowText('todo_list')).not.toContain('reference');
  expect(rowText('todo_list')).not.toContain('sample trace');
  expect(signup).toContain('sample trace');
});

test('a gym registered as local/NAME shows the QA gate its approval saved under the folder name', async () => {
  // `deepgym qa word_count --approve` names the report after the folder it was given.
  serve({
    '/api/environments': () => Response.json([env('local/word_count')]),
    '/api/qa': () => Response.json([{ ...REPORT, environment: 'word_count' }]),
  });
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowText('local/word_count')).not.toContain('not checked');
  const gate = row('local/word_count')?.querySelector('[title^="Shortcut answer must earn nothing: failed"]');
  expect(gate).not.toBeNull();
});

/** A judged trace of a gym the registry does not list, as a run from a folder of your own records. */
const OUTSIDE = trace('t5', {
  environment: 'notes_gym',
  started_at: '2026-12-02T00:00:00Z',
  score: 0.5,
  passed: false,
});

/** The API with that trace, whose gym the server lists among those not registered. */
const WITH_OUTSIDE = {
  '/api/trace-files': () => Response.json({ ...TRACES, traces: [OUTSIDE, ...TRACES.traces] }),
  '/api/unregistered': () => Response.json(['notes_gym']),
};

test('a gym outside the registry that a trace names has a row with its last score, and opens its runs', async () => {
  // Checked too: a gym that ran opens its runs, never its QA report.
  serve({
    ...WITH_OUTSIDE,
    '/api/qa': () => Response.json([REPORT, { ...REPORT, environment: 'notes_gym' }]),
  });
  await render(<EnvironmentsPage />);
  await settle();

  const outside = rowText('notes_gym');
  expect(outside).toContain('not registered');
  expect(outside).toContain('0.50');
  expect(outside).not.toContain('not yet run');
  // Its tasks and level only its folder knows.
  const [, tasks, level] = rowCells(row('notes_gym')).map((cell) => cell.textContent);
  expect([tasks, level]).toEqual(['-', '-']);
  expect(document.body.textContent).toContain('4 of 4');
  expect(document.querySelector('fieldset[aria-label="Category"] button')?.textContent).toBe('All4');
  await click(row('notes_gym'));
  expect(navigation.router.push.mock.calls).toEqual([['/traces/?environment=notes_gym']]);
});

// It has no kind, level or category to match, so only a search keeps it.
test.each([
  ['kind=single-turn', false],
  ['difficulty=easy', false],
  ['domain=browser', false],
  ['q=notes', true],
  ['q=coin', false],
])('with ?%s a gym outside the registry is listed: %p', async (query, listed) => {
  serve(WITH_OUTSIDE);
  navigation.reset('/environments/', query);
  await render(<EnvironmentsPage />);
  await settle();

  expect(row('notes_gym') !== undefined).toBe(listed);
});

test('the traces of starter examples load, yet neither has a row: the server lists no example as a gym', async () => {
  // `deepgym screen` traced two examples, which neither the registry list nor the unregistered one names.
  const screened = ['coin_change', 'fizzbuzz'].map((environment, index) =>
    trace(`e${index}`, { environment, started_at: '2026-12-02T00:00:00Z', score: 1, passed: true }),
  );
  serve({
    '/api/environments': () => Response.json([env('todo_list')]),
    '/api/trace-files': () => Response.json({ ...TRACES, traces: screened }),
  });
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowIds()).toEqual(['todo_list']);
});

test('a folder QA checked that nothing ran has a row with its gate, and opens its report', async () => {
  serve({ '/api/qa': () => Response.json([{ ...REPORT, environment: 'checked_only' }]) });
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowText('checked_only')).toContain('not registered');
  expect(rowText('checked_only')).not.toContain('not checked');
  await click(row('checked_only'));
  expect(navigation.router.push.mock.calls).toEqual([['/qa/detail/?env=checked_only']]);
});

test('sorting by the last judged run puts runs without a verdict last, never as 0', async () => {
  const judgedLow = trace('t9', {
    environment: 'todo_list',
    started_at: '2026-12-01T03:00:00Z',
    score: 0.1,
    passed: false,
  });
  serve({ '/api/trace-files': () => Response.json({ ...TRACES, traces: [judgedLow, ...TRACES.traces] }) });
  await render(<EnvironmentsPage />);
  await settle();

  await click(columnHead('Last judged runScore'));
  // Ascending: 0.10, then 0.25, then the one with no verdict; a 0 would have come first.
  expect(rowIds()).toEqual(['todo_list', 'coin_change', 'signup_form']);
});

test('a stored pass that no shortcut check backs sorts and reads as inconclusive, never as a pass', async () => {
  const unbacked = { ...UNPROBED, environment: 'signup_form' };
  const passed = report(
    'coin_change',
    UNPROBED.checks.map((item) => check(item.name, 'pass', item.details)),
  );
  serve({ '/api/qa': () => Response.json([passed, unbacked, { ...REPORT, environment: 'todo_list' }]) });
  await render(<EnvironmentsPage />);
  await settle();

  await click(columnHead('QA gate'));
  // Ascending, the ones that need a look first: failed, then the unbacked pass, then the real pass.
  expect(rowIds()).toEqual(['todo_list', 'signup_form', 'coin_change']);
  const shortcut = row('signup_form')?.querySelector('[title^="Shortcut answer"]');
  expect(shortcut?.getAttribute('title')).toStartWith(
    'Shortcut answer must earn nothing: inconclusive. Skipped: stub_fails, hack_resistant. ',
  );
});

test('Enter on the sample trace link opens the trace only, never the row too', async () => {
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  const link = row('signup_form')?.querySelector('a');
  if (!link) throw new Error('no sample trace link');
  link.focus();
  for (const type of ['keydown', 'keyup'] as const) {
    await act(async () => {
      link.dispatchEvent(new KeyboardEvent(type, { key: 'Enter', bubbles: true, cancelable: true }));
    });
  }
  await settle();
  expect(navigation.router.push.mock.calls).toEqual([]);
});

test('a table short of room keeps the environment, its QA gate and its last verdict', async () => {
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  /** Whether an element leaves a table that is narrower than 40rem. */
  const leaves = (item: Element) => item.classList.contains('@max-[40rem]:hidden');
  const headers = [...document.querySelectorAll('[role="columnheader"]')];
  expect(headers.map((item) => [item.textContent, leaves(item)])).toEqual([
    ['Environment', false],
    ['Tasks', true],
    ['Level', true],
    ['QA gate', false],
    ['Last judged runScore', false],
  ]);

  /** The text a narrow table still shows of `node`. */
  const kept = (node: Node): string =>
    node instanceof Element
      ? leaves(node)
        ? ''
        : [...node.childNodes].map(kept).join('')
      : (node.textContent ?? '');
  const last = (id: string) => {
    const cell = row(id)?.querySelector('td:last-child');
    if (!cell) throw new Error(`no row for ${id}`);
    return kept(cell);
  };
  // The score, the verdict without its reason, or that nothing ran: who, when and the link leave.
  expect(last('coin_change')).toBe('fail0.25');
  expect(last('signup_form')).toBe('no verdict');
  expect(last('todo_list')).toBe('not yet run');
});
