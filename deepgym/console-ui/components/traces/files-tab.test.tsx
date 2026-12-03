import { afterEach, expect, mock, test } from 'bun:test';
import { button, cleanup, click, pageText, render } from '@/test/dom';
import { action, STEPS, step } from '@/test/traces';
import { FilesTab } from './files-tab';

afterEach(cleanup);

/** The buttons of the writes to the file shown: what each says, and which one is pressed. */
const writes = () =>
  [...document.querySelectorAll('fieldset[aria-label="Writes to notes/plan.md"] button')].map(
    (item) => `${item.textContent}${item.getAttribute('aria-pressed') === 'true' ? ', pressed' : ''}`,
  );

test('each write to the file shown is a button to its step, and a rejected write says so in words', async () => {
  const rejected = step(5, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'step three' }),
    applied: false,
  });
  const onSelect = mock();
  await render(<FilesTab steps={[...STEPS, rejected]} selected={2} onSelect={onSelect} />);

  // The file as of step 3, the selected one: its write is the pressed button.
  expect(writes()).toEqual(['step 2', 'step 3, pressed', 'step 5, rejected']);
  await click(button('step 5, rejected'));
  expect(onSelect).toHaveBeenLastCalledWith(4);
});

test('before a file is first written no write is pressed, and the tab says when it was', async () => {
  await render(<FilesTab steps={STEPS} selected={0} onSelect={mock()} />);

  expect(writes()).toEqual(['step 2', 'step 3']);
  expect(pageText()).toContain('Not written yet at step 1; first written at step 2.');
});
