import { afterEach, beforeEach, expect, test } from 'bun:test';
import type { HarborImport, TaskSet } from '@/lib/types';
import { alert, button, cleanup, click, fakeFetch, render, settle, type } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { env } from '@/test/runs-page';
import { page, taskset } from '@/test/tasksets';

// After the navigation mock, so the page gets the recording router.
const { TaskSetsPage } = await import('./tasksets-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/tasksets/'));

/** The API: task sets are listed empty; POST /tasksets answers with `reply`. */
function serve(reply: (body: unknown) => Response) {
  const posts: unknown[] = [];
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      const body: unknown = JSON.parse(String(init.body));
      posts.push(body);
      return reply(body);
    }
    if (url.startsWith('/api/environments')) {
      return Response.json([env('echo', 'multi-turn'), env('reverse', 'multi-turn')]);
    }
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

  expect(alert()?.textContent).toBe("Unknown environments: ['gone']");
  expect(navigation.router.push).not.toHaveBeenCalled();
  expect(button('Create task set')?.disabled).toBe(false);
});

/** The API: task sets are listed empty; POST /tasksets/harbor-import answers with `reply`. */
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

  await type(document.querySelector('input[placeholder="~/datasets/harbor/tasks"]'), '/data/harbor/tasks/');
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

  await type(document.querySelector('input[placeholder="~/datasets/harbor/tasks"]'), '/data/tasks');
  await click(button('Import'));

  const text = document.querySelector('dialog')?.textContent ?? '';
  expect(text).toContain('Imported 1 task as tasks');
  expect(text).toContain('These 2 folders are not valid Harbor tasks and were left out:');
  expect(text).toContain('bad-tomltask.toml is not valid TOML');
  expect(text).toContain('bad-timeoutagent timeout must be > 0');
  expect(navigation.router.push).not.toHaveBeenCalled();
  await click(button('Open task set'));
  expect(navigation.router.push.mock.calls).toEqual([['/tasksets/detail/?id=h1']]);
});

test('one folder left out reads in the singular', async () => {
  serveImport(imported([{ folder: 'bad-toml', error: 'task.toml is not valid TOML' }]));
  navigation.reset('/tasksets/', 'import=harbor');
  await render(<TaskSetsPage />);
  await settle();

  await type(document.querySelector('input[placeholder="~/datasets/harbor/tasks"]'), '/data/tasks');
  await click(button('Import'));

  expect(document.querySelector('dialog')?.textContent).toContain(
    'This folder is not a valid Harbor task and was left out:',
  );
});

test("a refused import shows the API's reason", async () => {
  serveImport(Response.json({ detail: '/nope is not a folder on this machine' }, { status: 422 }));
  navigation.reset('/tasksets/', 'import=harbor');
  await render(<TaskSetsPage />);
  await settle();

  await type(document.querySelector('input[placeholder="~/datasets/harbor/tasks"]'), '/nope');
  await click(button('Import'));

  expect(alert()?.textContent).toBe('/nope is not a folder on this machine');
  expect(navigation.router.push).not.toHaveBeenCalled();
});
