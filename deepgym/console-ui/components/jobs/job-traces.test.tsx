import { afterEach, expect, spyOn, test } from 'bun:test';
import type { JobDetail } from '@/lib/types';
import { cards, cardText, close, open, scrollIntoView, strips } from '@/test/job-traces';
import { asSent, DESKTOP, jobPath, MIXED, UNJUDGED } from '@/test/jobs';

afterEach(close);

test('a job opens on its traces as a grid of cards, each one a link to its trace', async () => {
  const requested = await open(MIXED);

  expect(document.querySelector('[role="tab"][aria-selected="true"]')?.textContent).toBe('Traces12');
  expect(cards().map((card) => card.querySelector('a')?.getAttribute('href') ?? null)).toEqual(
    MIXED.episodes.map((episode) => episode.trace_id && `/traces/detail?id=${episode.trace_id}`),
  );
  const [first, , partial] = cardText();
  expect(first).toContain('coin_change #1');
  expect(first).toContain('9 steps');
  expect(first).toContain('pass1.00');
  expect(first).toContain('10.8s');
  // A run that did not pass and earned part of the score says so, as the strip draws it.
  expect(partial).toContain('partial0.60');
  // A run with no trace yet shows its status and links nowhere.
  expect(cardText()[11]).toBe('fizzbuzz #3queued');
  expect(cards()[11].querySelector('a')).toBeNull();
  // Only a computer-use job has screens to fetch.
  expect(requested).toEqual([jobPath(MIXED)]);
  expect(document.querySelectorAll('img')).toHaveLength(0);
});

test('a run without a verdict says so with its reason, never as a zero or a failure', async () => {
  await open(MIXED);

  const [refused, died] = cardText().slice(5, 7);
  expect(refused).toContain('two_sum #3');
  expect(refused).toContain('no verdictprovider_error');
  // The sandbox failed this one, so the server calls its episode failed; it still has no verdict.
  expect(died).toContain('merge_intervals #1');
  expect(died).toContain('no verdictsandbox_error');
  for (const card of [refused, died]) {
    for (const wrong of ['fail', '0.00', '0%', '$0.00']) expect(card).not.toContain(wrong);
  }
  // The card's tooltip says how the run stopped, once, and the whole error.
  expect(cards()[5].querySelector('a')?.title).toBe(
    'two_sum #3: provider_error - 529 overloaded: the model provider had no capacity',
  );
  // The server's "failed" status is never the word for a run nothing judged.
  expect(cards()[6].querySelector('a')?.title).toBe(
    'merge_intervals #1: no verdict - sandbox_error - SandboxError: the sandbox exited before the verifier ran',
  );
});

test('a job nothing judged shows dashes for its score and rate, never zeros or failures', async () => {
  await open(UNJUDGED);

  const text = document.body.textContent ?? '';
  // The reasons come from the episodes: this job was stored without them.
  expect(strips()).toEqual(['4 no verdict (provider_error 3, sandbox_error 1)']);
  expect(text).toContain('0 graded, 4 no verdict');
  expect(text).toContain('Mean score-no run graded');
  expect(text).toContain('pass@1-no run graded');
  for (const wrong of ['0%', '0.00', '$0.00']) expect(text).not.toContain(wrong);
  expect(cards()).toHaveLength(4);
  for (const card of cardText()) {
    expect(card).toContain('no verdict');
    expect(card).not.toContain('fail');
  }
});

test("a computer-use job fetches a card's screen only once the card is on screen", async () => {
  spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:shot');
  spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  const requested = await open(DESKTOP);

  expect(cards()).toHaveLength(6);
  expect(requested).toEqual([jobPath(DESKTOP)]);
  expect(document.querySelectorAll('img')).toHaveLength(0);

  await scrollIntoView();
  // The last screen of each run: the frame after its last step.
  expect(requested.slice(1)).toEqual(
    DESKTOP.episodes.map((episode) => `/api/traces/${episode.trace_id}/steps/${episode.steps}/screenshot`),
  );
  expect([...document.querySelectorAll('img')].map((image) => image.alt)).toEqual([
    'Last screen of settings_tabs #1',
    'Last screen of settings_tabs #2',
    'Last screen of todo_list #1',
    'Last screen of todo_list #2',
    'Last screen of expense_sheet #1',
    'Last screen of expense_sheet #2',
  ]);
  expect(document.body.textContent).not.toContain('First screen');
});

test('without a step count a card shows the first screen and says so, once its run has stopped', async () => {
  spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:shot');
  spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  // What the server sends today: no step count. One run is still going, one was cancelled unstarted.
  const sent = asSent(DESKTOP);
  const [going, cancelled, ...stopped] = sent.episodes;
  const job: JobDetail = {
    ...sent,
    episodes: [
      { ...going, status: 'running', has_verdict: null, passed: null, score: null },
      { ...cancelled, status: 'cancelled', has_verdict: null, passed: null, score: null, trace_id: null },
      ...stopped,
    ],
  };
  const requested = await open(job);
  await scrollIntoView();

  // A run still going is not asked for a screen: before its first one the answer would be "none",
  // and the card would keep it. The screen of a stopped run is its first, step 0.
  expect(requested.slice(1)).toEqual(
    stopped.map((episode) => `/api/traces/${episode.trace_id}/steps/0/screenshot`),
  );
  expect([...document.querySelectorAll('img')].map((image) => image.alt)).toEqual([
    'First screen of todo_list #1',
    'First screen of todo_list #2',
    'First screen of expense_sheet #1',
    'First screen of expense_sheet #2',
  ]);
  expect(cardText().map((card) => card.match(/^(No screen yet|No screen|First screen)/)?.[0])).toEqual([
    'No screen yet',
    'No screen',
    'First screen',
    'First screen',
    'First screen',
    'First screen',
  ]);
  // No step count, so no step badge either.
  expect(document.body.textContent).not.toMatch(/\d+ steps/);
});

test('a screen that fails to load reads "No screenshot", and the card still opens its trace', async () => {
  await open(DESKTOP, '', false);
  await scrollIntoView();

  expect(document.querySelectorAll('img')).toHaveLength(0);
  for (const card of cardText()) expect(card).toStartWith('No screenshot');
  expect(cards()[0].querySelector('a')?.getAttribute('href')).toBe(
    `/traces/detail?id=${DESKTOP.episodes[0].trace_id}`,
  );
});
