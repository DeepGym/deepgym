import { afterEach, expect, test } from 'bun:test';
import { cleanup, click, render } from '@/test/dom';
import { Harness, item, row, text } from '@/test/step-list';
import { detail, reply, step } from '@/test/traces';

afterEach(cleanup);

test("a reply recorded as the provider's JSON shows the model's words, never the JSON", async () => {
  const response = {
    id: 'msg_01',
    content: [
      { type: 'text', text: 'Making the file.\nIt holds hello.' },
      { type: 'tool_use', id: 'toolu_1', name: 'bash', input: { command: 'echo hello > out.txt' } },
    ],
  };
  const calls = {
    id: 'resp_02',
    output: [{ type: 'function_call', call_id: 'c', name: 'bash', arguments: '{}' }],
  };
  const steps = [
    step(1, { messages: reply(JSON.stringify(response)) }),
    step(2, { messages: reply(JSON.stringify(calls)) }),
  ];
  await render(<Harness trace={detail('api', {}, steps)} />);

  expect(item(1)).toBe('1Run lsMaking the file.1 more lineIt holds hello.');
  expect(text()).not.toContain('msg_01');
  // A reply of tool calls alone is a reply all the same: no words, and no note that none was recorded.
  await click(row(2));
  expect(item(2)).toBe('2Run ls');
  expect(text()).not.toContain('resp_02');
});

test("the agent's closing answer, which no step followed, shows after the last step as its final answer", async () => {
  const trace = detail('answered', {}, [step(1, { messages: reply('Listing.') }), step(2)]);
  const response = { id: 'msg_09', content: [{ type: 'text', text: 'The total is 42.\nIt is in B31.' }] };
  trace.trace.unattached_messages = [
    { role: 'tool', content: 'B31 = 42', token_ids: null, logprobs: null },
    ...reply(JSON.stringify(response)),
  ];
  await render(<Harness trace={trace} />);
  const answer = () =>
    document.querySelector('section[aria-label="Steps"] section[aria-label="Final answer"]');

  expect(answer()?.textContent).toBe('Final answerThe total is 42.\nIt is in B31.');
  // After the last step, in the list's own scroll.
  expect(answer()?.previousElementSibling?.querySelector('[data-step="2"]')).not.toBeNull();
  expect(text()).not.toContain('msg_09');
  expect(text()).not.toContain('B31 = 42');
  cleanup();

  // No closing answer, no section.
  await render(<Harness trace={detail('t')} />);
  expect(answer()).toBeNull();
});

const NO_REPLIES = 'This run recorded no model messages, so the steps show what the agent did, not why.';

test('a run with no model message says so once, above its steps', async () => {
  await render(<Harness trace={detail('plain', {}, [step(1), step(2)])} />);

  expect(text().split(NO_REPLIES)).toHaveLength(2);
  // Above the steps, where it is read before any of them is opened: no step says it again.
  expect([item(1), item(2)]).toEqual(['1Run ls', '2Run ls']);
  expect(row(1)?.hasAttribute('aria-describedby')).toBe(false);
});

test('a step with no model message, in a run that has them, says so when it opens', async () => {
  const steps = [step(1), step(2), step(3, { messages: reply('Listing once more.') })];
  await render(<Harness trace={detail('mixed', {}, steps)} />);

  expect(text()).not.toContain(NO_REPLIES);
  expect(row(1)?.textContent).toBe('1Run ls');
  expect(item(1)).toBe('1Run lsNo model message was recorded for this step.');
  // Only the open step says it, and a step with a message never does.
  expect(item(2)).toBe('2Run ls');
  await click(row(3));
  expect(item(1)).toBe('1Run ls');
  expect(item(3)).toBe('3Run lsListing once more.');
});
