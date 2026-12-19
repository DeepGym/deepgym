import { afterEach, beforeEach, expect, test } from 'bun:test';
import { alerts, button, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { env, noRuns, page, serve } from '@/test/runs-page';

// After the navigation mock, so the page gets the recording router.
const { RunsPage } = await import('./runs-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/runs/', 'new=echo'));

test('starting one run opens it, and nothing navigates after', async () => {
  const posts = serve();
  await render(<RunsPage />);
  await settle();
  await click(button('Start 1 run'));

  expect(posts).toEqual([['echo']]);
  expect(navigation.router.push.mock.calls).toEqual([['/runs/detail/?id=r1']]);
  expect(navigation.router.replace).not.toHaveBeenCalled();
  // Still submitting until that navigation unmounts the dialog, so it can't start the run twice.
  expect(button('Starting')?.disabled).toBe(true);
});

test('starting an eval shows its group, and nothing navigates after', async () => {
  const posts = serve();
  await render(<RunsPage />);
  await settle();
  await click(document.querySelector('[role="option"][data-key="reverse"]'));
  await click(button('Start 2 runs'));

  expect(posts).toEqual([['echo', 'reverse']]);
  expect(navigation.router.replace.mock.calls).toEqual([['/runs/?group=g1']]);
  expect(navigation.router.push).not.toHaveBeenCalled();
});

test('cancel closes the dialog without starting anything', async () => {
  const posts = serve();
  await render(<RunsPage />);
  await settle();
  await click(button('Cancel'));

  expect(posts).toEqual([]);
  expect(navigation.router.replace.mock.calls).toEqual([['/runs/', { scroll: false }]]);
  expect(navigation.router.push).not.toHaveBeenCalled();
});

const options = () =>
  [...document.querySelectorAll('dialog [role="option"]')].map((item) => item.textContent);

/** What the page asks for around the dialog: custom code may run here, and nothing has run yet. */
function around(url: string) {
  if (url === '/api/runs/config') return Response.json({ local_custom_code: true });
  if (url.startsWith('/api/runs?')) return noRuns();
  return url.startsWith('/api/attempts?') ? page([]) : undefined;
}

test('an environment that needs an agent is not offered, and one the dialog was opened for says where to start it', async () => {
  navigation.reset('/runs/', 'new=desktop%2Fnotes');
  const posts: unknown[] = [];
  fakeFetch((url, init) => {
    if (init?.method === 'POST') posts.push(init.body);
    if (url === '/api/environments') {
      return Response.json([env('echo'), env('desktop/notes', 'computer-use'), env('shell', 'multi-turn')]);
    }
    return around(url);
  });
  await render(<RunsPage />);
  await settle();

  // Only what a run can grade is listed: the two that need an agent are jobs.
  expect(options()).toEqual(['echoecho']);
  const notice = document.querySelector('dialog [role="status"]');
  expect(notice?.textContent).toBe(
    'desktop/notes is a computer-use environment: it needs an agent, not a solution, so a run cannot start it. Start it from New job.',
  );
  expect(notice?.querySelector('a')?.getAttribute('href')).toMatch(/^\/jobs\/?\?new=1$/);
  // It is not selected, so nothing can be started and refused.
  expect(document.querySelector('dialog')?.textContent).toContain('0 selected');
  expect(button('Start runs')?.disabled).toBe(true);
  expect(posts).toEqual([]);
});

test('an environment the dialog was opened for that does not exist says so, and is not started', async () => {
  navigation.reset('/runs/', 'new=no_such_env');
  serve();
  await render(<RunsPage />);
  await settle();

  expect(document.querySelector('dialog [role="status"]')?.textContent).toBe(
    'No environment is named no_such_env.',
  );
  expect(button('Start runs')?.disabled).toBe(true);
});

test('pasting code shows the task of the one selected environment, and never guesses a function name', async () => {
  const task = '# Echo\n\n## Function Signature\n\ndef echo(text: str) -> str:';
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    if (url === '/api/environments') return Response.json([env('echo'), env('cyber/reverse')]);
    if (url === '/api/environments/echo') return Response.json({ ...env('echo'), task });
    return around(url);
  });
  await render(<RunsPage />);
  await settle();
  // The reference needs no task: nothing is asked for until code is to be pasted.
  expect(requested).not.toContain('/api/environments/echo');

  await click(button('Paste code'));
  const dialog = () => document.querySelector('dialog');
  expect(dialog()?.textContent).toContain('echo task.md');
  expect(dialog()?.textContent).toContain('def echo(text: str) -> str:');
  const box = dialog()?.querySelector('textarea');
  expect(box?.getAttribute('placeholder')).toBe('Paste the code the task asks for');
  expect(dialog()?.innerHTML).not.toContain('def solve');

  // With two selected, the one code runs against both, and no single task is shown.
  await click(document.querySelector('[role="option"][data-key="cyber/reverse"]'));
  expect(dialog()?.textContent).not.toContain('task.md');
  expect(requested.filter((url) => url.startsWith('/api/environments/'))).toEqual(['/api/environments/echo']);
});

test('environments that are loading, or did not load, are never shown as none matching', async () => {
  const held = fakeFetch();
  await render(<RunsPage />);
  await settle();
  const dialog = () => document.querySelector('dialog');
  expect(dialog()?.textContent).toContain('Loading environments');
  expect(dialog()?.textContent).not.toContain('No environment matches');

  const environments = held.find((request) => request.url.startsWith('/api/environments'));
  await environments?.reply(Response.json({ detail: 'the registry is unreadable' }, { status: 500 }));
  expect(alerts()).toEqual(['Could not load environments: the registry is unreadable']);
  expect(dialog()?.textContent).not.toContain('No environment matches');
});

test('with no gym of yours to list, the picker says there is none yet, not that none matches', async () => {
  const held = fakeFetch();
  await render(<RunsPage />);
  await settle();
  const environments = held.find((request) => request.url.startsWith('/api/environments'));
  await environments?.reply(Response.json([]));

  const dialog = document.querySelector('dialog')?.textContent;
  expect(dialog).toContain('No environments yet');
  expect(dialog).not.toContain('No environment matches');
});
