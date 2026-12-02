import { afterEach, beforeEach, expect, test } from 'bun:test';
import { act } from 'react';
import type {
  AgentOption,
  EnvironmentSummary,
  JobCreate,
  JobPage,
  JobProviders,
  JobSummary,
} from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobsPage } = await import('./jobs-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/jobs/', 'new=1'));

const env = (id: string, kind: EnvironmentSummary['kind']): EnvironmentSummary => ({
  id,
  name: id,
  kind,
  type: 'coding',
  difficulty: 'easy',
  domain: 'coding',
  family: '',
  tags: [],
  variants: 1,
});

const agent = (fields: Partial<AgentOption> & Pick<AgentOption, 'kind' | 'env_kind'>): AgentOption => ({
  label: fields.kind,
  provider: 'anthropic',
  cli: false,
  unavailable: null,
  ...fields,
});

const PROVIDERS: JobProviders = {
  providers: [
    { provider: 'anthropic', env_var: 'ANTHROPIC_API_KEY', key_set: true },
    { provider: 'openai', env_var: 'OPENAI_API_KEY', key_set: false },
  ],
  agents: [
    agent({ kind: 'anthropic-completion', env_kind: 'single-turn', label: 'Anthropic reply' }),
    agent({ kind: 'anthropic-tool', env_kind: 'multi-turn', unavailable: 'no tools here' }),
    agent({ kind: 'claude-code', env_kind: 'multi-turn', label: 'Claude Code CLI', cli: true }),
    agent({
      kind: 'openai-computer',
      env_kind: 'computer-use',
      label: 'OpenAI computer use',
      provider: 'openai',
      unavailable: 'OPENAI_API_KEY is not set',
    }),
  ],
};

const job = (id: string, fields: Partial<JobSummary> = {}): JobSummary => ({
  id,
  name: '',
  environments: ['sorting', 'two_sum', 'fizzbuzz'],
  agent: 'anthropic-completion',
  model: 'claude-test',
  repeats: 2,
  mode: 'local',
  provider: 'local',
  max_seconds: null,
  created_at: '2026-10-13T10:00:00Z',
  cancelled_at: null,
  status: 'completed',
  episode_count: 6,
  finished: 6,
  running: 0,
  queued: 0,
  cancelled: 0,
  judged: 4,
  passed: 3,
  no_verdict: 2,
  mean_score: 0.8,
  pass_at_1: 0.75,
  ...fields,
});

/** The console API: POST /jobs answers with job j1; the list is `page`. */
function serve(page: JobPage = { jobs: [], total: 0 }) {
  const posts: JobCreate[] = [];
  const requested: string[] = [];
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      posts.push(JSON.parse(String(init.body)));
      return Response.json(job('j1'));
    }
    requested.push(url);
    if (url === '/api/jobs/providers') return Response.json(PROVIDERS);
    if (url === '/api/runs/config') return Response.json({ local_custom_code: true });
    if (url.startsWith('/api/environments?kind=')) {
      const kind = url.split('=')[1] as EnvironmentSummary['kind'];
      return Response.json([env(`${kind}-a`, kind), env(`${kind}-b`, kind)]);
    }
    return Response.json(page);
  });
  return { posts, requested };
}

const button = (text: string) =>
  [...document.querySelectorAll('button')].find((item) => item.textContent?.trim().startsWith(text));

async function click(target: Element | null | undefined) {
  if (!(target instanceof HTMLElement)) throw new Error('nothing to click');
  await act(async () => target.click());
  await settle();
}

/** Type into the text field labelled `label`, as a user would. */
async function type(label: string, value: string) {
  const tag = [...document.querySelectorAll('label')].find((item) => item.textContent?.startsWith(label));
  const input = tag && document.getElementById(tag.htmlFor);
  if (!(input instanceof HTMLInputElement)) throw new Error(`no field ${label}`);
  const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
  await act(async () => {
    setValue?.call(input, value);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await settle();
}

const option = (key: string) => document.querySelector(`[role="option"][data-key="${key}"]`);

test('a single-turn job posts its environments, agent, model and repeats, then opens the job', async () => {
  const { posts } = serve();
  await render(<JobsPage />);
  await settle();

  expect(button('Start job')?.disabled).toBe(true);
  expect(document.body.textContent).toContain('This calls anthropic with your ANTHROPIC_API_KEY');
  await click(option('single-turn-a'));
  await type('Model', 'claude-test');
  await type('Repeats', '3');
  expect(document.body.textContent).toContain('(3 episodes)');
  await click(button('Start job'));

  expect(posts).toEqual([
    {
      name: '',
      environments: ['single-turn-a'],
      agent: 'anthropic-completion',
      model: 'claude-test',
      repeats: 3,
      mode: 'local',
      max_seconds: null,
      allow_model_credentials: false,
    },
  ]);
  expect(navigation.router.push.mock.calls).toEqual([['/jobs/detail/?id=j1']]);
});

test('a CLI agent needs a deadline and consent to expose the key before it can start', async () => {
  const { posts } = serve();
  await render(<JobsPage />);
  await settle();
  await click(button('multi-turn'));
  await click(option('multi-turn-a'));
  await type('Model', 'claude-test');

  // The tool agent can't run here, so the first agent that can is picked: Claude Code.
  expect(document.body.textContent).toContain('the deadline above is the only limit');
  expect(button('Start job')?.disabled).toBe(true);
  await type('Deadline per episode', '600');
  expect(button('Start job')?.disabled).toBe(true);
  await click(document.querySelector('label input[type="checkbox"]')?.closest('label'));
  await click(button('Start job'));

  expect(posts).toHaveLength(1);
  expect(posts[0]).toMatchObject({
    agent: 'claude-code',
    environments: ['multi-turn-a'],
    max_seconds: 600,
    allow_model_credentials: true,
  });
});

test('an agent that cannot run here says why and cannot start', async () => {
  const { posts } = serve();
  await render(<JobsPage />);
  await settle();
  await click(button('computer-use'));
  await click(option('computer-use-a'));
  await type('Model', 'gpt-test');

  expect(document.body.textContent).toContain(
    "OpenAI computer use can't run here: OPENAI_API_KEY is not set.",
  );
  expect(document.body.textContent).toContain('OPENAI_API_KEY not set');
  expect(button('Start job')?.disabled).toBe(true);
  expect(posts).toEqual([]);
});

const rowText = (text: string) =>
  [...document.querySelectorAll('[role="row"]')].find((row) => row.textContent?.includes(text))?.textContent;

test('the list shows each job a page at a time with scored-only metrics and no-verdict counts', async () => {
  navigation.reset('/jobs/');
  const newest = Array.from({ length: 25 }, (_, index) => job(`j${index}`, { name: `job ${index}` }));
  const { requested } = serve();
  fakeFetch((url) => {
    if (!url.startsWith('/api/jobs?')) return undefined;
    requested.push(url);
    return Response.json(
      url.includes('offset=25')
        ? { jobs: [job('old', { environments: ['only_env'], pass_at_1: null, judged: 0 })], total: 26 }
        : { jobs: newest, total: 26 },
    );
  });
  await render(<JobsPage />);
  await settle();

  expect(rowText('job 0')).toContain('75%');
  expect(rowText('job 0')).toContain('0.80');
  expect(rowText('job 0')).toContain('6/6');
  await click(document.querySelector('button[aria-label="Go to page 2"]'));

  expect(rowText('only_env')).toContain('only_env');
  expect(requested.filter((url) => url.startsWith('/api/jobs?'))).toEqual([
    '/api/jobs?offset=0&limit=25',
    '/api/jobs?offset=25&limit=25',
  ]);
});

test('an empty list says how to start a job', async () => {
  navigation.reset('/jobs/');
  serve();
  await render(<JobsPage />);
  await settle();

  expect(document.body.textContent).toContain('No jobs yet');
  expect(document.body.textContent).toContain('New job (press N)');
});
