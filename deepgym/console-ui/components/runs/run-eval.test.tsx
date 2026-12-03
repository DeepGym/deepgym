import { afterEach, beforeEach, expect, test } from 'bun:test';
import { alert, breadcrumb, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { noVerdict, run } from '@/test/runs';

// After the navigation mock, so the page gets the recording router.
const { RunDetailPage } = await import('./run-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/runs/detail/', 'id=r1'));

test('the eval list never counts a run without a verdict as failed, and source tabs show only with content', async () => {
  const group = [
    { ...run('r1'), group_id: 'g' },
    { ...run('r2'), group_id: 'g', ...noVerdict('verifier_error') },
  ];
  fakeFetch((url) => {
    if (url.startsWith('/api/runs?group_id=')) return Response.json({ runs: group, total: 2 });
    const id = url.match(/^\/api\/runs\/(r\d)$/)?.[1];
    return id ? Response.json({ ...run(id), group_id: 'g', reference: true }) : undefined;
  });
  await render(<RunDetailPage />);
  await settle();

  const text = document.body.textContent ?? '';
  expect(text).toContain('No eval verdict: 1 of 2 runs have no verdict');
  expect(text).toContain('no verdictverifier_error');
  expect(text).not.toContain('Eval failed');
  expect(text).not.toContain('Eval passed');
  // The run nothing judged is listed first; the open run is the one marked, and the other opens on a press.
  const rows = [...document.querySelectorAll('tbody tr')];
  expect(rows.map((row) => row.hasAttribute('data-current'))).toEqual([false, true]);
  // The score follows the badge of a judged run; the run nothing judged has its reason there and no score.
  expect(rows.map((row) => row.textContent)).toEqual(['echono verdictverifier_error', 'echopass1.00']);
  expect([...document.querySelectorAll('thead th')].map((head) => head.textContent)).toEqual([
    'Environment',
    'Verdict',
  ]);
  await click(rows[0]);
  expect(navigation.router.push.mock.calls).toEqual([['/runs/detail/?id=r2']]);
  // A reference run with no verifier output has only its solution to show.
  expect([...document.querySelectorAll('[role="tab"]')].map((tab) => tab.textContent)).toEqual(['Solution']);
  expect(breadcrumb()?.textContent).toBe('Runs/echo');
});

test('the eval list gives a reason the room of the score column it does not have', async () => {
  const group = [
    { ...run('r1'), group_id: 'g' },
    { ...run('r2'), group_id: 'g', ...noVerdict('verifier_error') },
  ];
  fakeFetch((url) => {
    if (url.startsWith('/api/runs?group_id=')) return Response.json({ runs: group, total: 2 });
    return url === '/api/runs/r1' ? Response.json({ ...run('r1'), group_id: 'g' }) : undefined;
  });
  await render(<RunDetailPage />);
  await settle();

  // A test has no layout: this reads the classes that have to agree. The cell says how much the
  // rest of its row keeps, and each cap on the badge and its reason reads that same name.
  const reason = document.querySelector('[title="verifier_error"]');
  const cell = [...(reason?.closest('td')?.classList ?? [])];
  expect(cell.filter((name) => name.includes('--verdict-rest'))).toHaveLength(1);
  const caps = [...(reason?.parentElement?.classList ?? [])].filter((name) => name.includes(':max-w-'));
  expect(caps.map((name) => name.includes('var(--verdict-rest,'))).toEqual([true, true]);
});

test('an eval that failed counts its passes over graded runs and names the ones with no verdict', async () => {
  const group = [
    { ...run('r1'), group_id: 'g' },
    { ...run('r2'), group_id: 'g', score: 0, passed: false },
    { ...run('r3'), group_id: 'g', status: 'failed', ...noVerdict('sandbox_error') },
  ];
  fakeFetch((url) => {
    if (url.startsWith('/api/runs?group_id=')) return Response.json({ runs: group, total: 3 });
    const id = url.match(/^\/api\/runs\/(r\d)$/)?.[1];
    return id ? Response.json({ ...run(id), group_id: 'g' }) : undefined;
  });
  await render(<RunDetailPage />);
  await settle();

  const text = document.body.textContent ?? '';
  expect(text).toContain('Eval failed: 1 of 2 graded runs passed, 1 with no verdict');
  expect(text).not.toContain('of 3 runs');
});

test('an eval that does not load says so where its card would be, and the run is still shown', async () => {
  fakeFetch((url) => {
    if (url.startsWith('/api/runs?group_id='))
      return Response.json({ detail: 'the database is locked' }, { status: 500 });
    return url === '/api/runs/r1' ? Response.json(run('r1')) : undefined;
  });
  await render(<RunDetailPage />);
  await settle();

  expect(alert()?.textContent).toBe("Could not load this run's eval: the database is locked");
  expect(breadcrumb()?.textContent).toBe('Runs/echo');
});

test('the eval card opens a comparison with this eval as the baseline, and the run shows its environment hash', async () => {
  const group = [
    { ...run('r1'), group_id: 'eval 1' },
    { ...run('r2'), group_id: 'eval 1' },
  ];
  fakeFetch((url) => {
    if (url.startsWith('/api/runs?group_id=')) return Response.json({ runs: group, total: 2 });
    const id = url.match(/^\/api\/runs\/(r\d)$/)?.[1];
    return id ? Response.json({ ...run(id), group_id: 'eval 1', environment_sha256: 'abc123' }) : undefined;
  });
  await render(<RunDetailPage />);
  await settle();

  const compare = [...document.querySelectorAll('a')].find((link) => link.textContent === 'Compare');
  // The link component adds the trailing slash only in a build, so the path is compared without it.
  const target = new URL(compare?.getAttribute('href') ?? '', 'http://deepgym.test');
  // Under Runs, so the sidebar and a phone's top bar name the section the comparison belongs to.
  expect(target.pathname.replace(/\/$/, '')).toBe('/runs/compare');
  expect(target.searchParams.get('a')).toBe('eval 1');
  expect(document.body.textContent).toContain('Environment hashabc123');
  // The two ids a reader takes elsewhere each copy whole.
  for (const [label, copied] of [
    ['Copy eval id', 'eval 1'],
    ['Copy environment hash', 'abc123'],
  ]) {
    await click(document.querySelector(`button[aria-label="${label}"]`));
    expect(await navigator.clipboard.readText()).toBe(copied);
  }
});
