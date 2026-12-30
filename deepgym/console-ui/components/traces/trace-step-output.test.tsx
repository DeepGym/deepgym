import { afterEach, expect, test } from 'bun:test';
import type { TraceDetail } from '@/lib/types';
import { call, cliDetail, NO_NETWORK, TURNS } from '@/test/cli-turns';
import { button, cleanup, click, pageText, phone, wideWindow } from '@/test/dom';
import { LONG_RUN } from '@/test/long-text';
import { item, row } from '@/test/step-list';
import { open, openTab, panel } from '@/test/trace-inspector';
import { action, cua, detail, screenSteps, shot, step } from '@/test/traces';

afterEach(cleanup);

/** How many times `needle` is on the page. */
const times = (needle: string) => pageText().split(needle).length - 1;

const PRINTED = 'orders 3\ncustomers 2';
const REFUSED = 'Error: no such shop\nTry shopctl --list.';
const NO_RESULT = 'No result: the run ended before this call returned.';

/** A run whose calls printed, never came back, failed, and were blocked by the sandbox, in that order. */
const run = cliDetail([
  ...TURNS.slice(0, 2),
  call('Bash', { command: 'shopctl tables' }, { output: PRINTED }),
  call('Bash', { command: 'sleep 99' }, { output: null, returned: false }),
  call('Bash', { command: 'shopctl sync' }, { output: REFUSED, failed: true }),
  call('WebFetch', { url: 'https://shop.example/orders' }, { output: NO_NETWORK, failed: true }),
]);

test('on a wide window on the Step tab, a selected call shows what came back once: in the inspector', async () => {
  // Each call, what its open row still says, and what came back from it.
  const calls = [
    [3, '3Ran: shopctl tables', PRINTED],
    [4, '4Ran: sleep 99', NO_RESULT],
    [5, '5Ran: shopctl syncfailedError: no such shop', REFUSED],
    [6, '6Called WebFetch: https://shop.example/ordersBlockedBlocked\nNo network in the sandbox', NO_NETWORK],
  ] as const;
  for (const [number, said, came] of calls) {
    cleanup();
    wideWindow();
    await open(run, `&step=${number}`);
    // How it ended stays under the row; what came back is only in the inspector.
    expect(item(number)).toBe(said);
    expect(times(came)).toBe(1);
    expect(panel()).toContain(`Output${came}`);
  }
});

test("on a wide window an agent's selected step shows its observation once: in the inspector", async () => {
  wideWindow();
  const ran = step(1, {
    action: action({ content: 'shopctl tables' }),
    observation: { content: PRINTED, step: 1, done: false, screenshot: null, metadata: null },
  });
  await open(detail('graded', {}, [ran]));

  expect(times(PRINTED)).toBe(1);
  expect(panel()).toContain(`Observation${PRINTED}`);
});

test('on a wide window with another tab open, what came back stays under the selected row', async () => {
  // A file the run left on disk gives it a Files tab.
  const filed: TraceDetail = {
    ...run,
    trace: {
      ...run.trace,
      files_changed: [{ path: '/work/report.csv', change: 'created', size_bytes: 120 }],
    },
  };
  for (const [query, label] of [
    ['grade', 'Grade'],
    ['info', 'Info'],
    ['files', 'Files1'],
  ]) {
    cleanup();
    wideWindow();
    await open(filed, `&step=3&tab=${query}`);
    expect(openTab()).toBe(label);
    expect(item(3)).toBe(`3Ran: shopctl tables${PRINTED}`);
    expect(times(PRINTED)).toBe(1);
  }
});

test("a desktop trace stays on its Screen tab when a step is picked, so the step's output shows under its row", async () => {
  const seen = 'The search box holds Groceries.';
  const steps = screenSteps('cua').map((one) =>
    one.index === 2 ? { ...one, observation: { ...shot('cua', 2), content: seen } } : one,
  );
  wideWindow();
  await open(cua({}, steps));
  await click(row(2));

  expect(openTab()).toBe('Screen');
  expect(item(2)).toBe(`2Type "Groceries"Reply 2.${seen}`);
  expect(times(seen)).toBe(1);
});

test('stacked, the open row shows what came back right under it, and the inspector under the list has it too', async () => {
  // The desktop width the tests give, under the split, then a phone's.
  for (const narrow of [() => {}, phone]) {
    cleanup();
    narrow();
    await open(run, '&step=3');
    expect(item(3)).toBe(`3Ran: shopctl tables${PRINTED}`);
    expect(panel()).toContain(`Output${PRINTED}`);
  }
});

test('what came back from a call opens in pages when it is too long for one', async () => {
  wideWindow();
  await open(cliDetail([call('Bash', { command: 'shopctl test' }, { output: LONG_RUN })]));
  await click(button('Show all 1,201 lines'));

  expect(document.querySelector('nav[aria-label="output pages"]')).toBeTruthy();
  expect(panel()).toContain('to 1,201 of 1,201');
});
