import { afterEach, expect, test } from 'bun:test';
import { cleanup, pageText, render } from '@/test/dom';
import { environment } from '@/test/environment-detail';
import { undecided } from '@/test/qa';
import { QATab } from './qa-tab';

afterEach(cleanup);

test.each([
  ['a code gym, on this machine', environment('amounts'), 'deepgym qa amounts'],
  [
    'a multi-turn gym, on this machine too',
    environment('local/fix_amounts', 'multi-turn'),
    'deepgym qa local/fix_amounts',
  ],
  [
    'a Harbor task, where its image is built',
    environment('mine/ledger', 'single-turn', { type: 'tool-use', tags: ['harbor'] }),
    'deepgym qa mine/ledger --mode e2b',
  ],
  [
    'a computer-use gym, where there is a desktop',
    environment('expenses', 'computer-use'),
    'deepgym qa expenses --mode daytona',
  ],
  // What the gym needs decides, never what it is called or how its author tagged it.
  ['a code gym with a misleading name', environment('harbor/desktop'), 'deepgym qa harbor/desktop'],
  [
    'a code gym about harbors',
    environment('berths', 'single-turn', { tags: ['harbor', 'scheduling'] }),
    'deepgym qa berths',
  ],
  [
    'a tool-use gym with tags of its own',
    environment('invoices', 'single-turn', { type: 'tool-use', tags: ['pandas'] }),
    'deepgym qa invoices',
  ],
])('a gym with no report names a command that can check it: %s', async (_, env, command) => {
  await render(<QATab env={env} report={null} error={undefined} />);

  expect(document.querySelector('code')?.textContent).toBe(command);
  expect(pageText()).toContain(`Not checked yet.Run ${command} to check that its reference passes`);
});

test('a report opens with its verdict and reason in two lines at most, over the details they are cut from', async () => {
  const judged = undecided('verifier-raises');
  await render(<QATab env={environment('rates')} report={judged} error={undefined} />);

  expect(document.querySelector('p .line-clamp-2')?.textContent).toBe(
    "QA inconclusive, see reference_passes: The verifier's own code raised an error, so it judged nothing (0 of 7 checks passed, 7 inconclusive)",
  );
  expect(document.querySelector('li')?.textContent).toContain(judged.checks[0].details);
});
