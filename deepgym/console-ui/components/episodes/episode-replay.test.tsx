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

test('an episode without any screenshot gives the screenshot space to the observation', async () => {
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, false)])} />);

  expect(document.body.textContent).not.toContain('No screenshot');
  expect(grid()?.firstElementChild?.textContent).toContain('observation 0');
  expect(document.body.textContent?.match(/observation 0/g)).toHaveLength(1);
});

test('an episode with screenshots keeps the screenshot pane, saying when a step has none', async () => {
  fakeFetch();
  await render(<EpisodeReplay episode={episode([frame(0, false), frame(1, true)])} />);

  expect(grid()?.firstElementChild?.textContent).toContain('No screenshot at this step');
  expect(grid()?.textContent).not.toContain('observation 0');
  expect(document.body.textContent).toContain('observation 0');
});
