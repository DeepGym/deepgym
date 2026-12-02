import { afterEach, expect, test } from 'bun:test';
import type { EpisodeDetail, Frame } from '@/lib/types';
import { cleanup, fakeFetch, render } from '@/test/dom';
import { EpisodeReplay } from './episode-replay';

afterEach(cleanup);

const frame = (index: number, has_screenshot: boolean): Frame => ({
  index,
  content: `output ${index}`,
  done: false,
  metadata: null,
  action: {
    action_type: 'bash',
    content: 'ls',
    x: null,
    y: null,
    to_x: null,
    to_y: null,
    path: null,
    amount: 1,
  },
  reward: null,
  has_screenshot,
});

const episode = (frames: Frame[]): EpisodeDetail => ({
  id: 'ep',
  environment: 'write_out',
  steps: frames.length,
  total_reward: 0,
  score: 1,
  passed: true,
  has_verdict: true,
  error_type: null,
  created_at: '2026-10-23T10:00:00Z',
  frames,
  result: null,
});

/** The replay's main grid: the screenshot (or the observation in its place), then the side panes. */
const grid = () => document.querySelector('.grid');

/** The text of the grid's two columns: the step that is shown, then what is beside it. */
const columns = () => [...(grid()?.children ?? [])].map((column) => column.textContent ?? '');

test('an episode without any screenshot gives the screenshot space to the observation', async () => {
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, false)])} />);

  expect(document.body.textContent).not.toContain('No screenshot');
  expect(grid()?.firstElementChild?.textContent).toContain('observation 0');
  expect(document.body.textContent?.match(/observation 0/g)).toHaveLength(1);
});

test('a text step reads top to bottom, the observation then the action, with the steps beside it', async () => {
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, false)])} />);

  const [shown, beside] = columns();
  expect(shown).toMatch(/observation 0.*Actionbash: ls/s);
  expect(beside).toStartWith('Ran 2 steps');
});

test('an episode of one step counts it in the singular', async () => {
  await render(<EpisodeReplay episode={episode([frame(0, false)])} />);

  expect(columns()[1]).toMatch(/^Ran 1 step(?!s)/);
});

test('the timeline offers its zoom only when there are more steps than a track holds at full size', async () => {
  const steps = (count: number) => episode(Array.from({ length: count }, (_, index) => frame(index, false)));
  const zoom = () =>
    [...document.querySelectorAll('button')]
      .map((item) => item.getAttribute('aria-label'))
      .filter((label) => label?.startsWith('Zoom'));

  const { rerender } = await render(<EpisodeReplay episode={steps(10)} />);
  expect(zoom()).toEqual([]);

  await rerender(<EpisodeReplay episode={steps(11)} />);
  expect(zoom()).toEqual(['Zoom out', 'Zoom 1x, reset to 1x', 'Zoom in']);
});

test('a step without a reward shows none, while a judged 0 reads 0.00', async () => {
  const judged = { ...frame(1, false), reward: 0 };
  await render(<EpisodeReplay episode={episode([frame(0, false), judged])} />);

  const title = (step: number) => document.querySelector(`[data-step="${step}"]`)?.getAttribute('title');
  expect(title(0)).toBe('Step 0: bash: ls');
  expect(title(1)).toBe('Step 1: bash: ls, reward 0.00');
  // The first step is the one shown, and its action names no reward.
  expect(document.body.textContent).not.toContain('reward');
});

test('an episode with screenshots keeps the screenshot pane, saying when a step has none', async () => {
  fakeFetch();
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, true)])} />);

  expect(grid()?.firstElementChild?.textContent).toContain('No screenshot at this step');
  expect(grid()?.textContent).not.toContain('observation 0');
  expect(document.body.textContent).toContain('observation 0');
  // Beside a screen the action leads the side column, above the steps.
  expect(columns()[1]).toStartWith('Actionbash: ls');
});
