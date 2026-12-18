import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { GlossaryProvider } from '@/lib/glossary';
import type { RunDetail } from '@/lib/types';
import { alert, alerts, breadcrumb, button, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { GLOSSARY, glossaryAnswer, tipOnFocus } from '@/test/glossary';
import { navigation } from '@/test/navigation';
import { noVerdict, run } from '@/test/runs';

// After the navigation mock, so the page gets the recording router.
const { RunDetailPage } = await import('./run-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/runs/detail/', 'id=r1'));

const REFUSED = 'Custom code runs locally only with --allow-local-exec';

/** The API for runs r1 and r2; POST /runs answers with `rerun`. */
function serve(rerun: () => Response) {
  const posts: unknown[] = [];
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      posts.push(JSON.parse(String(init.body)));
      return rerun();
    }
    const id = url.match(/^\/api\/runs\/(r\d)$/)?.[1];
    return id ? Response.json(run(id)) : undefined;
  });
  return posts;
}

const runAgain = () => button('Run again');
const clickRunAgain = () => click(runAgain());

test('the four headline facts are in the size of a headline figure, the verdict beside its fill', async () => {
  const passed: RunDetail = { ...run('r1'), mode: 'auto', duration_ms: 840 };
  fakeFetch((url) => (url === '/api/runs/r1' ? Response.json(passed) : undefined));
  await render(<RunDetailPage />);
  await settle();

  const values = [...document.querySelectorAll('.metric-strip .text-stat-value')];
  expect(values.map((value) => value.textContent)).toEqual(['pass', '1.00', '840ms', 'local']);
  expect(values[0].querySelector('.bg-verdict-pass-solid')).not.toBeNull();
  // The mode that was asked for is said where the provider is another word.
  expect(document.querySelector('.metric-strip')?.textContent).toContain('Providerlocalauto mode');
});

test('a refused rerun shows the API error and stays on the run', async () => {
  const posts = serve(() => Response.json({ detail: REFUSED }, { status: 403 }));
  await render(<RunDetailPage />);
  await settle();
  await clickRunAgain();

  expect(posts).toEqual([{ environments: ['echo'], mode: 'local', solution: 'print(1)' }]);
  expect(alert()?.textContent).toContain(REFUSED);
  expect(navigation.router.push).not.toHaveBeenCalled();
  expect(runAgain()?.disabled).toBe(false);
});

test('a rerun that starts opens the new run, clearing an earlier error', async () => {
  let refuse = true;
  serve(() =>
    refuse
      ? Response.json({ detail: REFUSED }, { status: 403 })
      : Response.json([{ ...run('r2'), status: 'queued', score: null, passed: null, has_verdict: null }]),
  );
  await render(<RunDetailPage />);
  await settle();
  await clickRunAgain();
  expect(alert()).not.toBeNull();

  refuse = false;
  await clickRunAgain();
  expect(alert()).toBeNull();
  expect(navigation.router.push.mock.calls).toEqual([['/runs/detail/?id=r2']]);
});

test("a refused rerun's error stays with its run", async () => {
  serve(() => Response.json({ detail: REFUSED }, { status: 403 }));
  const { rerender } = await render(<RunDetailPage />);
  await settle();
  await clickRunAgain();
  expect(alert()).not.toBeNull();

  navigation.reset('/runs/detail/', 'id=r2');
  await rerender(<RunDetailPage />);
  await settle();
  expect(document.body.textContent).toContain('r2');
  expect(alert()).toBeNull();
});

test('the source tab is kept in the address, and an address that names one opens on it', async () => {
  // A custom solution of an environment with a reference: its diff has a tab of its own.
  fakeFetch((url) => {
    if (url.startsWith('/api/environments/')) return Response.json({ reference: 'print(0)' });
    const id = url.match(/^\/api\/runs\/(r\d)$/)?.[1];
    return id ? Response.json(run(id)) : undefined;
  });
  const tabs = () => [...document.querySelectorAll('[role="tab"]')];
  const selected = () => document.querySelector('[role="tab"][aria-selected="true"]')?.textContent;
  const { rerender } = await render(<RunDetailPage />);
  await settle();
  expect(tabs().map((tab) => tab.textContent)).toEqual(['Solution', 'Diff vs reference']);
  expect(selected()).toBe('Solution');
  // The code block of the design system, numbered: its label is text alone, and the one icon in
  // its header is the copy button's.
  const block = () => document.querySelector('[role="tabpanel"] figure');
  const lines = () =>
    [...(block()?.querySelectorAll('.ui-codec__line') ?? [])].map((line) => [
      line.textContent,
      line.hasAttribute('data-marked'),
    ]);
  expect(block()?.querySelector('figcaption')?.textContent).toBe('solution.py');
  expect(lines()).toEqual([['1print(1)', false]]);
  expect(block()?.querySelectorAll('figcaption svg')).toHaveLength(
    block()?.querySelectorAll('figcaption button svg').length ?? 0,
  );

  await click(tabs()[1]);
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual([
    '/runs/detail/?id=r1&source=diff',
    { scroll: false },
  ]);
  // A refresh or a pasted link opens on the same tab.
  navigation.search = new URLSearchParams('id=r1&source=diff');
  await rerender(<RunDetailPage />);
  await settle();
  expect(selected()).toBe('Diff vs reference');
  // The whole solution against the reference as text: each line behind its mark, the changed
  // ones highlighted, and how many of each in the block's label.
  expect(block()?.querySelector('figcaption')?.textContent).toBe(
    'reference_solution.py -> solution.py, +1 -1',
  );
  expect(lines()).toEqual([
    ['- print(0)', true],
    ['+ print(1)', true],
  ]);
  // The first tab is the page's own address, with no parameter.
  await click(tabs()[0]);
  expect(navigation.router.replace.mock.calls.at(-1)).toEqual(['/runs/detail/?id=r1', { scroll: false }]);

  // A tab this run does not have, here its verifier output, opens on the solution.
  navigation.search = new URLSearchParams('id=r1&source=output');
  await rerender(<RunDetailPage />);
  await settle();
  expect(selected()).toBe('Solution');
});

test('a run the sandbox failed shows no verdict and diagnostics, never a failed or zero score', async () => {
  const broken: RunDetail = {
    ...run('r1'),
    status: 'completed',
    ...noVerdict('sandbox_error'),
    // The stored result keeps the placeholder the verifier protocol requires, and says it is no verdict.
    result: {
      score: 0,
      passed: false,
      output: '',
      stderr: 'sandbox died',
      exit_code: 2,
      execution_time_ms: 10,
      sandbox_id: 'sb-1',
      reward_components: null,
      metrics: null,
      seed: null,
      truncated: false,
      error_type: 'sandbox_error',
      cases: null,
      isolation: null,
      has_verdict: false,
    },
  };
  fakeFetch((url) => (url === '/api/runs/r1' ? Response.json(broken) : undefined));
  await render(<RunDetailPage />);
  await settle();

  const text = document.body.textContent ?? '';
  expect(text).toContain('no verdictsandbox_error');
  expect(text).toContain('Not graded');
  expect(text).not.toContain('Run failed');
  expect(text).not.toContain('0.00');
  expect(alert()).toBeNull();
});

test('a run that stopped on an error reads no verdict with its error type, never failed and never in red', async () => {
  const error = 'SandboxError: the sandbox exited before the verifier ran';
  const raised: RunDetail = { ...run('r1'), status: 'failed', ...noVerdict('sandbox_error'), error };
  fakeFetch((url) => (url === '/api/runs/r1' ? Response.json(raised) : undefined));
  await render(<RunDetailPage />);
  await settle();

  const text = document.body.textContent ?? '';
  // One card says where the run stands: nothing judged it, and why.
  expect(text).toContain('Verdictno verdictsandbox_errorScore-');
  expect(text).not.toContain('failed');
  // The error is shown whole, in the text color: nothing on the page is drawn as a failure.
  expect(document.querySelector('pre')?.textContent).toBe(error);
  expect(document.querySelector('[data-tone="danger"], [data-tone="success"]')).toBeNull();
  expect(document.querySelector('[class*="verdict-fail"], [class*="text-error"]')).toBeNull();
});

test("the verdict card's error type says in its tooltip what it means for a run with that verdict", async () => {
  const unjudged: RunDetail = { ...run('r1'), ...noVerdict('solution_error') };
  fakeFetch((url) => glossaryAnswer(url) ?? (url === '/api/runs/r1' ? Response.json(unjudged) : undefined));
  await render(
    <GlossaryProvider>
      <RunDetailPage />
    </GlossaryProvider>,
  );
  await settle();

  // The verifier failed on the solution's output: a verifier error, never a fail.
  const tip = await tipOnFocus('solution_error');
  expect(tip).toBe(`solution_error: ${GLOSSARY.error_types.solution_error.no_verdict}`);
  expect(document.querySelector('.metric-strip')?.textContent).toContain('Verdictno verdictsolution_error');
});

test('a run shows that it is loading, and a refresh that fails keeps it on screen and says why', async () => {
  jest.useFakeTimers();
  let down = false;
  let gone = false;
  const held = fakeFetch((url) => {
    if (url !== '/api/runs/r1') return undefined;
    if (gone) return Response.json({ detail: 'Run r1 not found' }, { status: 404 });
    return down ? Response.json({ detail: 'the server is restarting' }, { status: 503 }) : undefined;
  });
  await render(<RunDetailPage />);
  await settle();
  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe('Loading run r1');
  // The way back is there while the run loads.
  expect(breadcrumb()?.textContent).toBe('Runs/Run');

  const running = { status: 'running', score: null, passed: null, has_verdict: null, duration_ms: null };
  await held[0].reply(Response.json({ ...run('r1'), ...running, finished_at: null }));
  expect(document.body.textContent).toContain('Verdictrunning');
  expect(alert()).toBeNull();

  // The run is still going, so the page polls; the next poll fails.
  down = true;
  await act(async () => jest.advanceTimersByTime(1500));
  await settle();
  expect(alert()?.textContent).toBe(
    'Could not refresh this run, so the page shows what loaded last: the server is restarting',
  );
  expect(document.body.textContent).toContain('Verdictrunning');

  // It stopped on an error, so the API leaves it out: not found, never a stale page or an error.
  gone = true;
  await act(async () => jest.advanceTimersByTime(1500));
  await settle();
  expect(document.body.textContent).toContain('Run not foundOpen one from Runs.');
  expect(alerts()).toEqual([]);
});

test('a run stored without an environment hash says so, and a run the API does not have reads not found', async () => {
  serve(() => Response.json([]));
  await render(<RunDetailPage />);
  await settle();
  expect(document.body.textContent).toContain('Environment hashnot recorded');
  // With no hash there is nothing to copy; the eval id still copies.
  expect(document.querySelector('button[aria-label="Copy environment hash"]')).toBeNull();
  expect(document.querySelector('button[aria-label="Copy eval id"]')).not.toBeNull();

  cleanup();
  fakeFetch(() => Response.json({ detail: 'Run r1 not found' }, { status: 404 }));
  await render(<RunDetailPage />);
  await settle();
  // An unknown id and a run the API leaves out read the same: not found, with no error.
  expect(document.body.textContent).toContain('Run not foundOpen one from Runs.');
  expect(alerts()).toEqual([]);
  // The way back is the breadcrumb, not a panel with an icon.
  expect(breadcrumb()?.querySelector('a')?.getAttribute('href')).toMatch(/^\/runs\/?$/);
});
