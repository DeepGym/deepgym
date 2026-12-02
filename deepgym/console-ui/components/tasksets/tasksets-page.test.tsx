import { afterEach, beforeEach, expect, test } from 'bun:test';
import { act } from 'react';
import type { EnvironmentSummary, HarborImport, TaskSet, TaskSetPage, TaskSetSummary } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { TaskSetsPage } = await import('./tasksets-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/tasksets/'));

const env = (id: string): EnvironmentSummary => ({
  id,
  name: id,
  kind: 'multi-turn',
  type: 'multi-turn',
  difficulty: 'easy',
  domain: 'coding',
  family: '',
  tags: [],
  variants: 1,
});

const taskset = (id: string, overrides: Partial<TaskSetSummary> = {}): TaskSetSummary => ({
  id,
  name: `Set ${id}`,
  description: '',
  environments: ['echo', 'reverse'],
  created_at: '2026-10-20T10:00:00Z',
  updated_at: '2026-10-20T10:00:00Z',
  attempts: 0,
  best_model: null,
  best_mean_score: null,
  ...overrides,
});

const page = (tasksets: TaskSetSummary[]) =>
  Response.json({ tasksets, total: tasksets.length } satisfies TaskSetPage);

const rowText = (text: string) =>
  [...document.querySelectorAll('[role="row"]')].find((row) => row.textContent?.includes(text))?.textContent;

const button = (text: string) =>
  [...document.querySelectorAll('button')].find((item) => item.textContent?.trim() === text);

async function click(target: Element | null | undefined) {
  if (!(target instanceof HTMLElement)) throw new Error('nothing to click');
  await act(async () => target.click());
  await settle();
}

/** Type into a React-controlled input, as a user would. */
async function type(input: Element | null, value: string) {
  if (!(input instanceof HTMLInputElement)) throw new Error('no input');
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(input, value);
  await act(async () => input.dispatchEvent(new Event('input', { bubbles: true })));
}

test('lists task sets with attempts and the best model, and opens one', async () => {
  const best = taskset('t1', {
    attempts: 12,
    best_model: { kind: 'model', agent: 'react', model: 'qwen-8b', id: '["model","react","qwen-8b"]' },
    best_mean_score: 0.75,
  });
  fakeFetch((url) => (url.startsWith('/api/tasksets?') ? page([best, taskset('t2')]) : undefined));
  await render(<TaskSetsPage />);
  await settle();

  expect(rowText('Set t1')).toContain('qwen-8b');
  expect(rowText('Set t1')).toContain('0.75');
  expect(rowText('Set t1')).toContain('12');
  expect(rowText('Set t2')).toContain('-');

  await click(document.querySelector('[role="row"][data-key="t1"]'));
  expect(navigation.router.push.mock.calls).toEqual([['/tasksets/detail/?id=t1']]);
});

test('with no task sets, points to Import from Harbor and to the environments', async () => {
  fakeFetch(() => page([]));
  await render(<TaskSetsPage />);
  await settle();

  const empty = document.querySelector('tbody');
  expect(empty?.textContent).toContain('No task sets yet');
  expect(empty?.querySelector('a')?.getAttribute('href')).toBe('/environments/');
  const importButton = [...(empty?.querySelectorAll('button') ?? [])].find(
    (item) => item.textContent?.trim() === 'Import from Harbor',
  );
  await click(importButton);
  expect(navigation.router.replace.mock.calls).toEqual([['/tasksets/?import=harbor', { scroll: false }]]);
});

/** The console API: task sets are listed empty; POST /tasksets answers with `reply`. */
function serve(reply: (body: unknown) => Response) {
  const posts: unknown[] = [];
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      const body: unknown = JSON.parse(String(init.body));
      posts.push(body);
      return reply(body);
    }
    if (url.startsWith('/api/environments')) return Response.json([env('echo'), env('reverse')]);
    return page([]);
  });
  return posts;
}

test('the dialog creates a task set once it has a name and an environment, then opens it', async () => {
  const created: TaskSet = { ...taskset('new1'), name: 'Warm-up', environments: ['reverse'] };
  const posts = serve(() => Response.json(created, { status: 201 }));
  navigation.reset('/tasksets/', 'new=1');
  await render(<TaskSetsPage />);
  await settle();
  expect(button('Create task set')?.disabled).toBe(true);

  await type(document.querySelector('input[placeholder="e.g. Coding warm-up"]'), 'Warm-up');
  expect(button('Create task set')?.disabled).toBe(true);
  await click(document.querySelector('[role="option"][data-key="reverse"]'));
  await click(button('Create task set'));

  expect(posts).toEqual([{ name: 'Warm-up', description: '', environments: ['reverse'] }]);
  expect(navigation.router.push.mock.calls).toEqual([['/tasksets/detail/?id=new1']]);
});

test("the dialog shows the API's reason when it refuses, and stays open", async () => {
  serve(() => Response.json({ detail: "Unknown environments: ['gone']" }, { status: 422 }));
  navigation.reset('/tasksets/', 'new=1');
  await render(<TaskSetsPage />);
  await settle();

  await type(document.querySelector('input[placeholder="e.g. Coding warm-up"]'), 'Broken');
  await click(document.querySelector('[role="option"][data-key="echo"]'));
  await click(button('Create task set'));

  expect(document.querySelector('[role="alert"]')?.textContent).toBe("Unknown environments: ['gone']");
  expect(navigation.router.push).not.toHaveBeenCalled();
  expect(button('Create task set')?.disabled).toBe(false);
});

/** The console API: task sets are listed empty; POST /tasksets/harbor-import answers with `reply`. */
function serveImport(reply: Response) {
  const posts: unknown[] = [];
  fakeFetch((url, init) => {
    if (url === '/api/tasksets/harbor-import' && init?.method === 'POST') {
      posts.push(JSON.parse(String(init.body)));
      return reply;
    }
    return page([]);
  });
  return posts;
}

const imported = (invalid: HarborImport['invalid']): Response =>
  Response.json(
    {
      taskset: { ...taskset('h1'), name: 'tasks', environments: ['tasks/hello'] },
      invalid,
    } satisfies HarborImport,
    { status: 201 },
  );

test('importing from Harbor names the set after the folder and opens it', async () => {
  const posts = serveImport(imported([]));
  navigation.reset('/tasksets/', 'import=harbor');
  await render(<TaskSetsPage />);
  await settle();
  expect(button('Import')?.disabled).toBe(true);

  await type(
    document.querySelector('input[placeholder="~/datasets/terminal-bench/tasks"]'),
    '/data/harbor/tasks/',
  );
  await click(button('Import'));

  expect(posts).toEqual([{ path: '/data/harbor/tasks/', name: 'tasks', description: '' }]);
  expect(navigation.router.push.mock.calls).toEqual([['/tasksets/detail/?id=h1']]);
});

test('an import that leaves folders out lists every one before opening the set', async () => {
  serveImport(
    imported([
      { folder: 'bad-toml', error: 'task.toml is not valid TOML' },
      { folder: 'bad-timeout', error: 'agent timeout must be > 0' },
    ]),
  );
  navigation.reset('/tasksets/', 'import=harbor');
  await render(<TaskSetsPage />);
  await settle();

  await type(document.querySelector('input[placeholder="~/datasets/terminal-bench/tasks"]'), '/data/tasks');
  await click(button('Import'));

  const text = document.querySelector('[role="dialog"]')?.textContent ?? '';
  expect(text).toContain('Imported 1 task as tasks');
  expect(text).toContain('bad-tomltask.toml is not valid TOML');
  expect(text).toContain('bad-timeoutagent timeout must be > 0');
  expect(navigation.router.push).not.toHaveBeenCalled();
  await click(button('Open task set'));
  expect(navigation.router.push.mock.calls).toEqual([['/tasksets/detail/?id=h1']]);
});

test("a refused import shows the API's reason", async () => {
  serveImport(Response.json({ detail: '/nope is not a folder on this machine' }, { status: 422 }));
  navigation.reset('/tasksets/', 'import=harbor');
  await render(<TaskSetsPage />);
  await settle();

  await type(document.querySelector('input[placeholder="~/datasets/terminal-bench/tasks"]'), '/nope');
  await click(button('Import'));

  expect(document.querySelector('[role="alert"]')?.textContent).toBe('/nope is not a folder on this machine');
  expect(navigation.router.push).not.toHaveBeenCalled();
});
