import { afterEach, beforeEach, expect, test } from 'bun:test';
import { RUN_MODES } from '@/lib/types';
import {
  buttonStartingWith as button,
  cleanup,
  click,
  fakeFetch,
  render,
  settle,
  type as typeInto,
} from '@/test/dom';
import { serve } from '@/test/jobs-page';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobsPage } = await import('./jobs-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/jobs/', 'new=1'));

/** Type into the text field labelled `label`, as a user would. */
async function type(label: string, value: string) {
  const tag = [...document.querySelectorAll('label')].find((item) => item.textContent?.startsWith(label));
  await typeInto(tag && document.getElementById(tag.htmlFor), value);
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
  await type('Model', 'demo-model-a');
  // A repeat count that is not a whole number from 1 says what it takes, and the job cannot start.
  await type('Repeats', '0');
  expect(document.body.textContent).toContain('A whole number, 1 or more');
  expect(button('Start job')?.disabled).toBe(true);
  await type('Repeats', '3');
  expect(document.body.textContent).not.toContain('A whole number, 1 or more');
  expect(document.body.textContent).toContain('(3 runs)');
  await click(button('Start job'));

  expect(posts).toEqual([
    {
      name: '',
      environments: ['single-turn-a'],
      agent: 'anthropic-completion',
      model: 'demo-model-a',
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
  await type('Model', 'demo-model-a');

  // The tool agent can't run here, so the first agent that can is picked: Claude Code.
  expect(document.body.textContent).toContain('the deadline above is the only limit');
  expect(button('Start job')?.disabled).toBe(true);
  await type('Deadline per run', '600');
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
  await type('Model', 'demo-model-b');

  expect(document.body.textContent).toContain(
    "OpenAI computer use can't run here: OPENAI_API_KEY is not set.",
  );
  expect(document.body.textContent).toContain('OPENAI_API_KEY not set');
  expect(button('Start job')?.disabled).toBe(true);
  expect(posts).toEqual([]);
});

/** The select labelled `label`, and the line under it that describes it. */
const select = (label: string) =>
  [...document.querySelectorAll('dialog [role="combobox"]')].find((box) =>
    (box.getAttribute('aria-labelledby') ?? '')
      .split(' ')
      .some((id) => document.getElementById(id)?.textContent === label),
  );
const message = (label: string) =>
  document.getElementById(select(label)?.getAttribute('aria-describedby') ?? '')?.textContent;

test('the agent list says which environments it is for, and an agent that cannot run says why in it', async () => {
  serve();
  await render(<JobsPage />);
  await settle();

  // Two of the agents fit a single-turn environment: the list says so, and that there are others.
  expect(message('Agent')).toBe(
    'Agents for single-turn environments: one model reply is the answer. Other kinds have their own.',
  );
  await click(button('multi-turn'));
  expect(message('Agent')).toContain('Agents for multi-turn environments');

  await click(select('Agent'));
  const list = document.getElementById(select('Agent')?.getAttribute('aria-controls') ?? '');
  const agents = [...(list?.querySelectorAll('[role="option"]') ?? [])].map((item) => [
    item.textContent,
    item.getAttribute('aria-disabled'),
  ]);
  expect(agents).toEqual([
    ['anthropic-toolno tools here', 'true'],
    ['Claude Code CLI', null],
  ]);
});

test('the billing warning says a job takes no limit, and what does bound it', async () => {
  serve();
  await render(<JobsPage />);
  await settle();
  await click(option('single-turn-a'));
  await click(option('single-turn-b'));
  await type('Repeats', '3');

  const warning = () =>
    [...document.querySelectorAll('dialog [role="status"]')]
      .map((notice) => notice.textContent)
      .find((text) => text?.startsWith('This calls'));
  expect(warning()).toBe(
    'This calls anthropic with your ANTHROPIC_API_KEY for every run (6 runs), and the provider bills each call. A job takes no output, turn or spend limit, and no time limit. To spend less, pick fewer environments or repeats. Cancelling the job from its page skips the runs that have not started.',
  );

  // A CLI agent has one limit, its deadline.
  await click(button('multi-turn'));
  expect(warning()).toContain(
    'A job takes no output, turn or spend limit; the deadline above is the only limit.',
  );
  expect(document.querySelector('dialog')?.textContent).toContain(
    'API keys, read where DeepGym was started:',
  );
});

test('agents and environments that do not load say why, instead of empty lists with no reason', async () => {
  fakeFetch((url) =>
    url === '/api/jobs/providers' || url.startsWith('/api/environments?kind=')
      ? Response.json({ detail: 'the registry is unreadable' }, { status: 500 })
      : undefined,
  );
  await render(<JobsPage />);
  await settle();

  const alerts = [...document.querySelectorAll('dialog [role="alert"]')].map((notice) => notice.textContent);
  expect(alerts).toEqual([
    'Could not load environments: the registry is unreadable',
    'Could not load the agents: the registry is unreadable',
  ]);
  expect(document.querySelector('dialog')?.textContent).not.toContain('No environment matches');
  expect(button('Start job')?.disabled).toBe(true);
});

const choice = (name: string) =>
  [...document.querySelectorAll('[role="option"]')].find((item) => item.textContent === name);
const keyCheckbox = () => document.querySelector('dialog label input[type="checkbox"]');

test.each([false, true])('Harbor keeps the key on the host after key consent %s', async (consent) => {
  const { posts } = serve();
  await render(<JobsPage />);
  await settle();
  if (consent) {
    await click(button('multi-turn'));
    await click(keyCheckbox()?.closest('label'));
    expect(keyCheckbox()).toHaveProperty('checked', true);
    await click(button('single-turn'));
  }
  await click(option('imported'));
  expect(message('Agent')).toContain('one Bash script or a live CLI session');
  await click(select('Agent'));
  await click(choice('Claude Code CLI'));
  await type('Model', 'test-model');
  await type('Deadline per run', '600');
  const notices = () =>
    [...document.querySelectorAll('dialog [role="status"]')].map((node) => node.textContent);
  const warning = 'Choose E2B for a Harbor CLI session. The provider key stays on the host.';
  for (const mode of RUN_MODES) {
    if (mode === 'e2b') continue;
    await click(select('Sandbox provider'));
    await click(choice(mode));
    expect(button('Start job')?.disabled).toBe(true);
    expect(notices()).toContain(warning);
    expect(keyCheckbox()).toBeNull();
  }
  await click(select('Sandbox provider'));
  await click(choice('e2b'));
  expect(notices()).not.toContain(warning);
  expect(notices()).toContain('The provider key stays on the host.');
  expect(keyCheckbox()).toBeNull();
  await click(button('Start job'));
  expect(posts[0]).toMatchObject({
    environments: ['imported'],
    agent: 'claude-code',
    mode: 'e2b',
    allow_model_credentials: false,
    host_relay: true,
  });
});

test.each([
  ['mixing Harbor with another single-turn task', ['imported', 'single-turn-a']],
  ['a gym about harbors, which only has the tag,', ['berths']],
])('%s offers no CLI agents', async (_, picked) => {
  serve();
  await render(<JobsPage />);
  await settle();
  for (const id of picked) await click(option(id));
  expect(message('Agent')).not.toContain('Harbor');
  await click(select('Agent'));
  expect(choice('Claude Code CLI')).toBeUndefined();
  expect(choice('Codex CLI')).toBeUndefined();
});
