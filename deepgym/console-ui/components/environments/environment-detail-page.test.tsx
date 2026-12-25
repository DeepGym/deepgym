import { afterEach, beforeEach, expect, test } from 'bun:test';
import type { RunPage, TraceFilePage } from '@/lib/types';
import { alerts, button, cleanup, click, pageText, render, settle } from '@/test/dom';
import { ENVS, environment, referenceRun, serve, TRACES } from '@/test/environment-detail';
import { navigation } from '@/test/navigation';
import { check, PASSING, report, UNCOVERED, UNPROBED } from '@/test/qa';
import { row, detail as traceDetail } from '@/test/traces';

// After the navigation mock, so the page reads ?id= and ?tab= from it.
const { EnvironmentDetailPage } = await import('./environment-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/environments/detail/', 'id=coin_change'));

const tabs = () => [...document.querySelectorAll('[role="tab"]')].map((tab) => tab.textContent);
const panel = () => document.querySelector('[role="tabpanel"]')?.textContent ?? '';
/** The path of the link that says `label`; Next drops the trailing slash outside the static build. */
const href = (label: string) =>
  [...document.querySelectorAll('a')]
    .find((item) => item.textContent === label)
    ?.getAttribute('href')
    ?.replace(/\/(?=\?|$)/, '');

test('an environment is its own page: breadcrumb, five tabs and the one main action', async () => {
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(document.querySelector('h1')?.textContent).toBe('Coin Change');
  expect(href('Environments')).toBe('/environments');
  expect(tabs()).toEqual(['Overview', 'Tasks1', 'Runs3', 'QA gate', 'Files']);
  await click(button('New run'));
  expect(navigation.router.push.mock.calls).toEqual([['/runs/?new=coin_change']]);
  expect(document.querySelector('[role="dialog"]')).toBeNull();
  expect(panel()).toContain('Return the fewest coins.');
  expect(panel()).toContain('What the policy causes (a wrong answer, a crash, a hang) scores 0.');
  expect(panel()).not.toMatch(/no verdict|left out/); // no word of runs the UI leaves out
  // The facts show once, on the overview: no card repeats them beside the tabs.
  expect(document.querySelector('aside')).toBeNull();
});

test('the overview opens the newest judged trace, shows the gate and copies the hashes the trace recorded', async () => {
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(href('Open trace')).toBe('/traces/detail?id=t1');
  expect(panel()).toContain('QA gatereference: passedempty: passedshortcut: passed');
  expect(href('Every check')).toBe('/qa/detail?env=coin_change');
  expect(panel()).toContain('e'.repeat(64));
  expect(document.querySelector('[aria-label="Copy verifier hash"]')).not.toBeNull();
});

test('the runs tab ranks judged scores and never scores an attempt not judged', async () => {
  navigation.reset('/environments/detail/', 'id=coin_change&tab=runs');
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();

  // The API lists only judged attempts, so the count says nothing of a verdict.
  expect(panel()).toContain('3 attempts.');
  expect(panel()).not.toContain('without a verdict');
  const boardRows = [...document.querySelectorAll('[role="tabpanel"] [role="row"]')].slice(1);
  const [reference, model] = boardRows.map((item) => item.textContent ?? '');
  expect(reference).toContain('reference solution');
  expect(reference).toContain('1.00');
  // Two attempts, one judged at 0.50: the mean is 0.50, not 0.25.
  expect(model).toContain('0.50');
  expect(model).not.toContain('0.25');
  expect(model).toContain('0/1');
  // The attempt count rides with the name, so a phone shows it too. An attempt the API lists
  // unjudged is still running: it is counted, never called "no verdict".
  expect(model).toContain('2 attempts');
  expect(model).not.toContain('verdict');
  expect(document.querySelector('[role="tabpanel"] [aria-label^="About"]')).toBeNull();
});

test('the QA gate tab says the verdict in one line, shows the gate rows and links to every check', async () => {
  navigation.reset('/environments/detail/', 'id=coin_change&tab=qa');
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(panel()).toContain('QA passed: 5 of 5 checks passed');
  for (const line of [
    'Reference solution must pass',
    'Empty answer must earn nothing',
    'Shortcut answer must earn nothing',
  ]) {
    expect(panel()).toContain(line);
  }
  expect(href('Every check')).toBe('/qa/detail?env=coin_change');
});

test('a computer-use environment lists every task, its actions and its reference episode, and has not been checked', async () => {
  navigation.reset('/environments/detail/', 'id=signup_form');
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(button('New run')).toBeUndefined();
  await click(button('Episodes'));
  expect(navigation.router.push.mock.calls).toEqual([['/episodes/?environment=signup_form']]);
  expect(panel()).toContain('Agentclick, done, type, default step limit 20');
  expect(pageText()).toContain('None yet. Run a job on this environment to record one.');
  expect(pageText()).toContain('not checked');
  // With no report there is no check to list: the link leads to the tab that says how to get one.
  expect(href('How to check it')).toBe('/environments/detail?id=signup_form&tab=qa');

  cleanup();
  navigation.reset('/environments/detail/', 'id=signup_form&tab=tasks');
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();
  // Each task row shows the line that tells it apart, never a blank row.
  const summaries = [...document.querySelectorAll('[role="tabpanel"] summary')].map(
    (item) => item.textContent,
  );
  expect(summaries).toEqual(['Task 1variant 0Sign up as Ada.', 'Task 2variant 1Sign up as Bob.']);

  cleanup();
  navigation.reset('/environments/detail/', 'id=signup_form&tab=qa');
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();
  expect(panel()).toContain('deepgym qa signup_form --mode daytona');
});

test('a failed registry list is an error on the runs tab and the overview, never an endless load', async () => {
  const failed = {
    '/api/environments': () => Response.json({ detail: 'registry unreadable' }, { status: 500 }),
  };
  navigation.reset('/environments/detail/', 'id=coin_change&tab=runs');
  serve(failed);
  await render(<EnvironmentDetailPage />);
  await settle();
  // The leaderboard's one line: what is missing, then the reason.
  expect(alerts()).toEqual(['Could not load traces and runsregistry unreadable']);

  cleanup();
  navigation.reset('/environments/detail/', 'id=coin_change');
  serve(failed);
  await render(<EnvironmentDetailPage />);
  await settle();
  expect(panel()).toContain('Could not load traces: registry unreadable');
});

test('a failed check outside the three controls shows as a fourth mark, so the gate never reads all green', async () => {
  const failing = report(
    'coin_change',
    PASSING.checks.map((item) =>
      item.name === 'deterministic' ? check(item.name, 'fail', item.details) : item,
    ),
  );
  serve({ '/api/qa': () => Response.json([failing]) });
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(panel()).toContain('shortcut: passedother: failed');
});

test('an unknown environment reads not found, with no error, under the breadcrumb back to the list', async () => {
  const reason = "Environment 'nope' not found. Run deepgym list to see the registered names.";
  navigation.reset('/environments/detail/', 'id=nope');
  serve({ '/api/environments/nope': () => Response.json({ detail: reason }, { status: 404 }) });
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(document.body.textContent).toContain('Environment not foundOpen one from Environments.');
  expect(alerts()).toEqual([]);
  expect(document.body.textContent).not.toContain(reason);
  expect(href('Environments')).toBe('/environments');
});

test('a stored pass that no shortcut check backs reads inconclusive on the overview and the QA gate tab', async () => {
  const unbacked = {
    '/api/qa': () => Response.json([{ ...UNPROBED, environment: 'coin_change' }]),
  };
  serve(unbacked);
  await render(<EnvironmentDetailPage />);
  await settle();
  expect(panel()).toContain('QA gatereference: passedempty: passedshortcut: inconclusive');
  expect(panel()).toContain('Skipped: stub_fails, hack_resistant');

  cleanup();
  navigation.reset('/environments/detail/', 'id=coin_change&tab=qa');
  serve(unbacked);
  await render(<EnvironmentDetailPage />);
  await settle();
  expect(panel()).toContain('QA inconclusive: no shortcut check ran (3 of 5 checks passed, 2 skipped)');
});

test('a report the gate left inconclusive for want of a shortcut check names the skipped checks on the overview', async () => {
  serve({
    '/api/qa': () => Response.json([{ ...UNCOVERED, environment: 'coin_change' }]),
  });
  await render(<EnvironmentDetailPage />);
  await settle();

  // Only what was skipped: the agent that kept busy ran, and the controls are what could not decide.
  expect(panel()).toContain('shortcut: inconclusiveSkipped: hack_resistantchecked');
});

test('a failed QA load is an error on the overview, never an endless load', async () => {
  serve({
    '/api/qa': () => Response.json({ detail: 'qa dir unreadable' }, { status: 500 }),
  });
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(panel()).toContain('QA gateCould not load QA reports: qa dir unreadable');
});

test('the runs tab says how many trace files the server could not read', async () => {
  navigation.reset('/environments/detail/', 'id=coin_change&tab=runs');
  // The count as the route of the trace files sends it: a number under `unreadable`.
  serve({
    '/api/trace-files?environment=coin_change': () =>
      Response.json({ ...TRACES, unreadable: 2 } satisfies TraceFilePage),
  });
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(panel()).toContain('2 trace files could not be read and are left out');
});

test('a gym outside the registry finishes loading, with the traces and runs that name it', async () => {
  const served = {
    '/api/environments/two_sum': () => Response.json(environment('two_sum')),
    '/api/qa': () => Response.json([]),
    '/api/trace-files?environment=two_sum': () =>
      Response.json({
        ...TRACES,
        traces: [row('t9', { environment: 'two_sum' })],
        total: 1,
      } satisfies TraceFilePage),
    '/api/trace-files/t9': () => Response.json(traceDetail('t9', { environment: 'two_sum' })),
    '/api/runs': () =>
      Response.json({
        runs: [referenceRun('r1'), referenceRun('r2', { environment: 'two_sum' })],
        total: 2,
      } satisfies RunPage),
  };
  navigation.reset('/environments/detail/', 'id=two_sum');
  serve(served);
  await render(<EnvironmentDetailPage />);
  await settle();
  expect(href('Open trace')).toBe('/traces/detail?id=t9');
  expect(tabs()).toEqual(['Overview', 'Tasks1', 'Runs2', 'QA gate', 'Files']);

  cleanup();
  navigation.reset('/environments/detail/', 'id=two_sum&tab=runs');
  serve(served);
  await render(<EnvironmentDetailPage />);
  await settle();
  expect(panel()).toContain('2 attempts.');
  expect(panel()).not.toContain('without a verdict');
});

test('a link that names an environment by its folder opens it under its full id, with the report of its folder', async () => {
  const toy = environment('cyber/web_path_traversal_toy');
  navigation.reset('/environments/detail/', 'id=web_path_traversal_toy&tab=qa');
  // Nothing answers the folder name: the page has to ask by the id the registry lists. The report
  // names the folder, as an approval of the folder does, and is the id's all the same.
  serve({
    '/api/environments': () => Response.json([...ENVS, toy]),
    '/api/environments/cyber/web_path_traversal_toy': () => Response.json(toy),
    '/api/qa': () => Response.json([{ ...PASSING, environment: 'web_path_traversal_toy' }]),
    '/api/trace-files?environment=cyber%2Fweb_path_traversal_toy&environment=web_path_traversal_toy': () =>
      Response.json({ ...TRACES, traces: [], total: 0 } satisfies TraceFilePage),
  });
  const { rerender } = await render(<EnvironmentDetailPage />);
  await settle();

  expect(document.querySelector('h1')?.textContent).toBe('cyber/web_path_traversal_toy');
  expect(panel()).toContain('Reference solution must pass');
  expect(panel()).not.toContain('Not checked yet.');
  // The report's page asks for it under the name it was saved by, from either tab.
  expect(href('Every check')).toBe('/qa/detail?env=web_path_traversal_toy');
  navigation.reset('/environments/detail/', 'id=web_path_traversal_toy');
  await rerender(<EnvironmentDetailPage />);
  expect(href('Every check')).toBe('/qa/detail?env=web_path_traversal_toy');
});

test('the runs tab lists every attempt under the leaderboard, newest first, and a row opens it', async () => {
  navigation.reset('/environments/detail/', 'id=coin_change&tab=runs');
  serve();
  await render(<EnvironmentDetailPage />);
  await settle();

  const attempts = [...document.querySelectorAll('[aria-label="Attempts"] tbody tr')];
  expect(attempts.map((item) => item.textContent)).toEqual([
    // No verdict: its reason, and no score.
    expect.stringMatching(/^Qwen\/Qwen3-8Bno verdictprovider_error-4/),
    expect.stringMatching(/^Qwen\/Qwen3-8Bfail0\.504/),
    expect.stringMatching(/^reference solutionpass1\.00-/),
  ]);
  await click(attempts[1]);
  expect(navigation.router.push.mock.calls).toEqual([['/traces/detail/?id=t1']]);
});
