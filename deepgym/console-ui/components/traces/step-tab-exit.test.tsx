import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { detail, step } from '@/test/traces';
import { StepTab } from './step-tab';

afterEach(cleanup);

const output = (content: string) => ({ content, step: 1, done: false, screenshot: null, metadata: null });
/** The notices of the step: a neutral one is a status, an error an alert. An empty live region is none. */
const notices = () =>
  [...document.querySelectorAll('[role="status"], [role="alert"]')].filter((notice) => notice.textContent);

test('a command that exited non-zero shows its code in the neutral tone, in no Error section', async () => {
  const exited = step(1, { exit_code: 2, observation: output('ls: cannot access orders: No such file') });
  await render(<StepTab detail={detail('t', {}, [exited])} selected={0} />);

  expect(document.querySelector('section[aria-label="Error"]')).toBeNull();
  expect(notices().map((notice) => [notice.getAttribute('role'), notice.textContent])).toEqual([
    ['status', 'Exit code 2\nls: cannot access orders: No such file'],
  ]);
  expect(notices()[0].className).toContain('text-text-secondary');
});

test('a step that failed says why in an Error section, whatever its exit code; one that went through, neither', async () => {
  await render(
    <StepTab detail={detail('t', {}, [step(1, { exit_code: 2, error: 'sandbox died' })])} selected={0} />,
  );
  expect(document.querySelector('section[aria-label="Error"]')?.textContent).toBe('Errorsandbox died');
  expect(notices().map((notice) => [notice.getAttribute('role'), notice.textContent])).toEqual([
    ['alert', 'sandbox died'],
  ]);

  cleanup();
  await render(<StepTab detail={detail('t', {}, [step(1)])} selected={0} />);
  expect(notices()).toEqual([]);
});
