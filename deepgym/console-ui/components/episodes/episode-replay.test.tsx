import { afterEach, expect, test } from 'bun:test';
import type { EpisodeDetail, Frame } from '@/lib/types';
import { cleanup, click, fakeFetch, pageText, render } from '@/test/dom';
import { fakeObjectUrls, png } from '@/test/screenshots';
import { action, detail, step } from '@/test/traces';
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
  trace: null,
});

/** The replay's main grid: the screenshot (or the observation in its place), then the side panes. */
const grid = () => document.querySelector('.grid');

/** The text of the grid's two columns: the step that is shown, then what is beside it. */
const columns = () => [...(grid()?.children ?? [])].map((column) => column.textContent ?? '');

test('an episode without any screenshot gives the screenshot space to the observation', async () => {
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, false)])} />);

  expect(document.body.textContent).not.toContain('No screenshot');
  expect(grid()?.firstElementChild?.textContent).toContain('observation before step 1');
  expect(document.body.textContent?.match(/observation before step 1/g)).toHaveLength(1);
});

test('a text step reads top to bottom, the observation then the action, with the steps beside it', async () => {
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, false)])} />);

  const [shown, beside] = columns();
  expect(shown).toMatch(/observation before step 1.*ActionRun ls/s);
  expect(beside).toStartWith('Ran 2 steps');
});

test('a step has the number its trace gives it: the first action is step 1 and the last frame is the end', async () => {
  fakeObjectUrls();
  fakeFetch(png);
  const ended: Frame = { ...frame(2, true), action: null };
  await render(<EpisodeReplay episode={{ ...episode([frame(0, true), frame(1, true), ended]), steps: 2 }} />);
  const blocks = () => [...document.querySelectorAll('[data-step]')];
  const screens = () => [...document.querySelectorAll('img')].map((img) => img.alt);

  expect(blocks().map((block) => block.textContent)).toEqual(['1', '2', 'end']);
  expect(blocks().map((block) => block.getAttribute('title'))).toEqual([
    'Step 1: Run ls',
    'Step 2: Run ls',
    'Final observation',
  ]);
  expect(pageText()).toContain('Step 1 of 2');
  expect(pageText()).toContain('observation before step 1');
  expect(screens()).toEqual(['Screen before step 1']);

  await click(blocks()[2]);
  expect(pageText()).toContain('observation at the end');
  expect(pageText()).not.toMatch(/Step \d of 2/);
  expect(screens()).toContain('Screen at the end');
});

test('after a rejected step the replay keeps the numbers its trace gives the steps', async () => {
  // The session rejected step 2, so the replay has no frame for it: its frames are steps 1 and 3.
  const steps = [step(1), step(2, { applied: false }), step(3, { action: action({ action_type: 'done' }) })];
  const trace = detail('t', {}, steps).trace;
  const done: Frame = { ...frame(1, false), action: { ...trace.steps[2].action } };
  const ended: Frame = { ...frame(2, false), action: null };
  await render(<EpisodeReplay episode={{ ...episode([frame(0, false), done, ended]), steps: 2, trace }} />);
  const blocks = () => [...document.querySelectorAll('[data-step]')];

  expect(blocks().map((block) => block.textContent)).toEqual(['1', '3', 'end']);
  expect(blocks()[1].getAttribute('title')).toBe('Step 3: Finish');
  await click(blocks()[1]);
  expect(pageText()).toContain('Step 3 of 3');
  expect(pageText()).toContain('observation before step 3');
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
  expect(title(0)).toBe('Step 1: Run ls');
  expect(title(1)).toBe('Step 2: Run ls, reward 0.00');
  // The first step is the one shown, and its action names no reward.
  expect(document.body.textContent).not.toContain('reward');
});

test('an episode with screenshots keeps the screenshot pane, saying when a step has none', async () => {
  fakeFetch();
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, true)])} />);

  expect(grid()?.firstElementChild?.textContent).toContain('No screenshot at this step');
  expect(grid()?.textContent).not.toContain('observation before step 1');
  expect(document.body.textContent).toContain('observation before step 1');
  // Beside a screen the action leads the side column, above the steps.
  expect(columns()[1]).toStartWith('ActionRun ls');
});
