import { afterEach, expect, test } from 'bun:test';
import { cleanup, pageText, render } from '@/test/dom';
import { environment } from '@/test/environment-detail';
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
    environment('mine/ledger', 'single-turn', { tags: ['harbor'] }),
    'deepgym qa mine/ledger --mode e2b',
  ],
  [
    'a computer-use gym, where there is a desktop',
    environment('expenses', 'computer-use'),
    'deepgym qa expenses --mode daytona',
  ],
  // What the gym needs decides, never what it is called.
  ['a code gym with a misleading name', environment('harbor/desktop'), 'deepgym qa harbor/desktop'],
])('a gym with no report names a command that can check it: %s', async (_, env, command) => {
  await render(<QATab env={env} report={null} error={undefined} />);

  expect(document.querySelector('code')?.textContent).toBe(command);
  expect(pageText()).toContain(`Not checked yet.Run ${command} to check that its reference passes`);
});
