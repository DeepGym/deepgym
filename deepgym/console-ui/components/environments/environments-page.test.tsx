import { afterEach, beforeEach, expect, test } from 'bun:test';
import type { EnvironmentDetail, EnvironmentSummary, EnvKind } from '@/lib/types';
import { button, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page reads ?kind= and ?env= from it.
const { EnvironmentsPage } = await import('./environments-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/environments/'));

const summary = (id: string, kind: EnvKind): EnvironmentSummary => ({
  id,
  name: id,
  kind,
  type: kind === 'single-turn' ? 'coding' : kind,
  difficulty: 'easy',
  domain: 'browser',
  family: '',
  tags: [],
  variants: 1,
});

const ENVS = [summary('coin_change', 'single-turn'), summary('signup_form', 'computer-use')];

const detail = (id: string, kind: EnvKind, extra: Partial<EnvironmentDetail>): EnvironmentDetail => ({
  ...summary(id, kind),
  variant: 0,
  task: 'Do the task.',
  verifier: 'print(1)',
  reference: null,
  reference_actions: null,
  allowed_actions: [],
  max_steps: null,
  metadata: {},
  ...extra,
});

function serve(detailed?: EnvironmentDetail) {
  fakeFetch((url) => {
    if (url === '/api/environments') return Response.json(ENVS);
    if (detailed && url === `/api/environments/${detailed.id}?variant=0`) return Response.json(detailed);
    return undefined;
  });
}

const rowIds = () =>
  [...document.querySelectorAll('[role="row"]')]
    .slice(1)
    .map((row) => row.querySelector('.font-mono')?.textContent);

test('lists environments of every kind, and the kind filter offers all three kinds', async () => {
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowIds()).toEqual(['coin_change', 'signup_form']);
  await click(button('All kinds'));
  const options = [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent);
  expect(options).toEqual(['All kinds', 'single-turn', 'multi-turn', 'computer-use']);
});

test('filtering by kind keeps only that kind', async () => {
  navigation.reset('/environments/', 'kind=computer-use');
  serve();
  await render(<EnvironmentsPage />);
  await settle();

  expect(rowIds()).toEqual(['signup_form']);
});

test('a computer-use drawer shows its episodes, actions, step limit and reference episode', async () => {
  navigation.reset('/environments/', 'env=signup_form');
  serve(
    detail('signup_form', 'computer-use', {
      allowed_actions: ['click', 'done', 'type'],
      max_steps: 20,
      reference_actions: [
        { action_type: 'done', content: '', x: null, y: null, to_x: null, to_y: null, path: null, amount: 1 },
      ],
    }),
  );
  await render(<EnvironmentsPage />);
  await settle();

  const drawer = document.querySelector('[aria-label="Environment details"]')?.textContent ?? '';
  expect(button('New run')).toBeUndefined();
  expect(drawer).toContain('Actionsclick, done, type');
  expect(drawer).toContain('Step limit20');
  const tab = [...document.querySelectorAll('[role="tab"]')].find(
    (item) => item.textContent === 'Reference episode',
  );
  expect(tab?.getAttribute('aria-disabled')).toBeNull();
  await click(button('Episodes'));
  expect(navigation.router.push.mock.calls).toEqual([['/episodes/?environment=signup_form']]);
});

test('a single-turn drawer offers a new run and its reference solution', async () => {
  navigation.reset('/environments/', 'env=coin_change');
  serve(detail('coin_change', 'single-turn', { reference: 'def solve(): ...' }));
  await render(<EnvironmentsPage />);
  await settle();

  expect(button('Episodes')).toBeUndefined();
  expect(document.body.textContent).not.toContain('Step limit');
  const tabs = [...document.querySelectorAll('[role="tab"]')].map((item) => item.textContent);
  expect(tabs).toEqual(['Task', 'Verifier', 'Reference solution', 'Metadata']);
  await click(button('New run'));
  expect(navigation.router.push.mock.calls).toEqual([['/runs/?new=coin_change']]);
});
