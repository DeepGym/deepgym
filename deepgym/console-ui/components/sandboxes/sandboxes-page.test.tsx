import { afterEach, beforeEach, expect, test } from 'bun:test';
import { act } from 'react';
import type { ProviderSandboxes, RunPage, RunSummary } from '@/lib/types';
import { alerts, button, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock: the page's top bar asks for the router.
const { SandboxesPage } = await import('./sandboxes-page');

beforeEach(() => navigation.reset('/sandboxes/'));
afterEach(cleanup);

const DAEMON_ERROR =
  'container list failed: Error: interrupted: "XPC connection error: Connection invalid" ' +
  'Ensure container system service has been started with `container system start`.';

/** Three hours back as `docker ps` prints it, on the clock of a zone nine hours ahead of UTC. */
const DOCKER_STARTED = `${new Date(Date.now() + 6 * 3_600_000).toISOString().slice(0, 19).replace('T', ' ')} +0900 JST`;

const providers: ProviderSandboxes[] = [
  { provider: 'apple', available: false, error: DAEMON_ERROR, sandboxes: [] },
  {
    provider: 'docker',
    available: true,
    error: null,
    sandboxes: [{ id: 'deepgym-ab12', image: 'python:3.12', state: 'running', started: DOCKER_STARTED }],
  },
];

const card = (title: string) =>
  [...document.querySelectorAll('section')].find(
    (section) => section.querySelector('h2')?.textContent === title,
  );

/** What the stats route says of a provider with `runs` runs: all judged, half of them passed. */
const stats = (runs: number) => ({
  current: {
    runs,
    finished: runs,
    passed: runs / 2,
    errors: 0,
    mean_score: runs ? 0.5 : null,
    mean_duration_ms: runs ? 1500 : null,
    judged_count: runs,
    no_verdict_count: 0,
    judged_mean_score: runs ? 0.5 : null,
  },
});

/** A run of `environment` on `provider` that finished three minutes ago with the verdict given. */
const run = (
  id: string,
  environment: string,
  provider: string,
  verdict: Pick<RunSummary, 'passed' | 'error_type'>,
): RunSummary => ({
  id,
  group_id: 'group',
  environment,
  mode: 'auto',
  provider,
  reference: true,
  status: 'completed',
  score: verdict.passed === null ? null : Number(verdict.passed),
  // The server says whether a finished run was judged; the badge reads that, it does not work it out.
  has_verdict: verdict.passed !== null,
  duration_ms: 1500,
  created_at: new Date(Date.now() - 3 * 60_000).toISOString(),
  finished_at: null,
  environment_sha256: null,
  ...verdict,
});

/**
 * Answers the list of sandboxes with `list`, a provider's stats with its count in `runs` (none
 * unless named) and the newest runs with `latest` (none unless given).
 */
const answer =
  (list: ProviderSandboxes[], runs: Record<string, number> = {}, latest: RunPage = { runs: [], total: 0 }) =>
  (url: string) => {
    const { pathname, searchParams } = new URL(url, 'http://ui');
    if (pathname === '/api/runs/stats')
      return Response.json(stats(runs[searchParams.get('provider') ?? ''] ?? 0));
    return Response.json(pathname === '/api/runs' ? latest : list);
  };

test('a runtime that is not running gets a calm note, with its raw error behind a disclosure', async () => {
  fakeFetch(answer(providers));
  await render(<SandboxesPage />);
  await settle();

  const apple = card('Apple container');
  const details = apple?.querySelector('details');
  expect(apple?.textContent).toContain('not running');
  expect(apple?.textContent).toContain("Apple container isn't running on this machine");
  expect(details?.open).toBe(false);
  expect(details?.querySelector('summary')?.textContent).toBe('Show the Apple container error');
  expect(details?.querySelector('pre')?.textContent).toBe(DAEMON_ERROR);
  expect(card('Docker')?.textContent).toContain('deepgym-ab12');
  expect(card('Docker')?.querySelector('details')).toBeNull();
});

test('a running runtime with no sandboxes says so in one line, without an empty table', async () => {
  fakeFetch(answer([{ provider: 'docker', available: true, error: null, sandboxes: [] }]));
  await render(<SandboxesPage />);
  await settle();

  const docker = card('Docker');
  expect(docker?.textContent).toContain('0 live');
  expect(docker?.textContent).toContain('No DeepGym sandboxes running');
  expect(docker?.querySelector('table')).toBeNull();
  expect(docker?.querySelector('details')).toBeNull();
});

test("Docker's start time reads as the time since, not as the timestamp it prints", async () => {
  fakeFetch(answer(providers));
  await render(<SandboxesPage />);
  await settle();

  const cells = [...(card('Docker')?.querySelectorAll('tbody tr > *') ?? [])].map((cell) => cell.textContent);
  expect(cells).toContain('3 hr. ago');
  expect(cells).not.toContain(DOCKER_STARTED);
});

test('the runs so far are counted by the provider they ran on, the most used first, and a row opens them', async () => {
  const asked: string[] = [];
  const reply = answer(providers, { docker: 2, local: 6 });
  fakeFetch((url) => {
    asked.push(url);
    return reply(url);
  });
  await render(<SandboxesPage />);
  await settle();

  const usage = card('Runs by provider');
  const rows = [...(usage?.querySelectorAll('tbody tr') ?? [])];
  // Every provider is asked for, and one without a run gets no row: no line of zeros.
  expect(asked.filter((url) => url.includes('/runs/stats')).toSorted()).toEqual(
    ['apple', 'daytona', 'docker', 'e2b', 'local', 'modal'].map((name) => `/api/runs/stats?provider=${name}`),
  );
  // No column counts runs without a verdict: the API lists none.
  expect(rows.map((row) => [...row.querySelectorAll('td')].map((cell) => cell.textContent))).toEqual([
    ['local', '6', '50%', '0.50', '1.5s', '0'],
    ['docker', '2', '50%', '0.50', '1.5s', '0'],
  ]);

  await click(rows[1]);
  // Runs opens on model runs: the link names the solutions' chip, the runs this card counts.
  expect(navigation.router.push.mock.calls).toEqual([['/runs/?kind=solutions&provider=docker']]);
});

test('the newest runs are listed with the provider each ran on, and a row opens its run', async () => {
  const asked: string[] = [];
  const reply = answer(
    providers,
    { docker: 1, local: 11 },
    {
      runs: [
        run('r2', 'zip_broadcast', 'docker', { passed: true, error_type: null }),
        run('r1', 'infrastructure-failure drill', 'local', { passed: null, error_type: 'provider_error' }),
      ],
      total: 12,
    },
  );
  fakeFetch((url) => {
    asked.push(url);
    return reply(url);
  });
  await render(<SandboxesPage />);
  await settle();

  const latest = card('Latest runs');
  const rows = [...(latest?.querySelectorAll('tbody tr') ?? [])];
  expect(asked).toContain('/api/runs?limit=8');
  // A run that ended without a verdict says so with its reason: never a fail, never a 0.
  expect(rows.map((row) => [...row.querySelectorAll('td')].map((cell) => cell.textContent))).toEqual([
    ['zip_broadcast', 'docker', 'pass', '1.5s', '3 min. ago'],
    ['infrastructure-failure drill', 'local', 'no verdictprovider_error', '1.5s', '3 min. ago'],
  ]);
  // The card lists a few, says how many of how many, and leads to the rest. The build ends the
  // address in a slash, a test does not.
  expect(latest?.textContent).toStartWith('Latest runs2 of 12All runs');
  const all = latest?.querySelector('a');
  expect(all?.textContent).toBe('All runs');
  expect(all?.getAttribute('href')?.replace('/?', '?')).toBe('/runs?kind=solutions');

  await click(rows[0]);
  expect(navigation.router.push.mock.calls).toEqual([['/runs/detail/?id=r2']]);
});

test('before the first solution run the usage card says so in one line, and no second empty card repeats it', async () => {
  fakeFetch(answer(providers));
  await render(<SandboxesPage />);
  await settle();

  const usage = card('Runs by provider')?.textContent;
  // It counts solution runs only. Model runs may exist, listed under Runs: never "No runs yet".
  expect(usage).toBe(
    'Runs by providerNo solution runs yetModel runs are not counted here: the Runs page lists them with their provider.',
  );
  expect(card('Runs by provider')?.querySelector('table')).toBeNull();
  expect(card('Latest runs')).toBeUndefined();
});

test('runs that fail to load show the error in their cards, and the sandboxes are still listed', async () => {
  fakeFetch((url) =>
    url.startsWith('/api/runs')
      ? Response.json({ detail: 'database is locked' }, { status: 500 })
      : Response.json(providers),
  );
  await render(<SandboxesPage />);
  await settle();

  expect(card('Runs by provider')?.textContent).toContain('Could not load stats');
  expect(card('Runs by provider')?.textContent).toContain('database is locked');
  expect(card('Latest runs')?.textContent).toContain('Could not load runs');
  expect(card('Latest runs')?.textContent).toContain('database is locked');
  // Announced as an error, like the same line of the Runs table.
  expect(alerts()).toContain('Could not load runsdatabase is locked');
  expect(card('Docker')?.textContent).toContain('deepgym-ab12');
});

/** Press `key` on the focused element, then settle. */
async function press(key: string) {
  await act(async () => {
    document.activeElement?.dispatchEvent(
      new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }),
    );
  });
  await settle();
}

test("a row's menu keeps the arrow keys while it is open, and Kill asks before it removes", async () => {
  const removed: string[] = [];
  const reply = answer(providers);
  fakeFetch((url, init) => {
    if (init?.method === 'DELETE') removed.push(url);
    return reply(url);
  });
  await render(<SandboxesPage />);
  await settle();

  const actions = document.querySelector<HTMLElement>('button[aria-label="Actions for deepgym-ab12"]');
  // As the keyboard gets there: the row takes the focus first, then its button.
  await act(async () => actions?.closest<HTMLElement>('[role="row"]')?.focus());
  await act(async () => actions?.focus());
  await click(actions);
  expect(document.activeElement?.textContent).toBe('Copy name');
  // Arrow down moves inside the menu; the table must not take the key and move to another row.
  await press('ArrowDown');
  expect(document.activeElement?.textContent).toBe('Kill');
  await press('Enter');

  expect(document.querySelector('[role="menu"]')).toBeNull();
  expect(document.querySelector('[role="alertdialog"]')?.textContent).toContain('Force-remove deepgym-ab12?');
  expect(removed).toEqual([]);
  await click(button('Kill'));
  expect(removed).toEqual(['/api/sandboxes/docker/deepgym-ab12']);
});

test('shows a loading state until the runtimes answer', async () => {
  fakeFetch();
  await render(<SandboxesPage />);

  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toContain(
    'Checking Docker and Apple container',
  );
});
