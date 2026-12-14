import { expect, test } from 'bun:test';
import { readReply, shownJson } from './reply';

/** What the page shows in place of what only the provider can read. */
const LEFT_OUT = '(left out)';
/** What only the provider can read, each marked so a test finds any of it left on the page. */
const SIG = `SIGMARK${'Q'.repeat(40)}`;
const RED = `REDMARK${'R'.repeat(40)}`;
const ENC = `ENCMARK${'gAAAAAB'.repeat(6)}`;

/** An Anthropic response with summarized thinking, as a completion agent records it. */
const ANTHROPIC = {
  id: 'msg_01',
  type: 'message',
  role: 'assistant',
  content: [
    { type: 'thinking', thinking: '\nThe range is inexact.\nCheck the step.\n', signature: SIG },
    { type: 'text', text: 'Here is the patch.' },
  ],
  usage: { input_tokens: 12, output_tokens: 30 },
};

/** An OpenAI response whose reasoning item carries its reasoning encrypted, with `summary`. */
const openaiReply = (summary: object[]) => ({
  id: 'resp_01',
  output: [
    { type: 'reasoning', id: 'rs_1', summary, encrypted_content: ENC },
    { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Done.' }] },
  ],
});

test("a provider's response reads as the model's text, with its thinking apart", () => {
  expect(readReply(JSON.stringify(ANTHROPIC))).toEqual({
    text: 'Here is the patch.',
    thinking: 'The range is inexact.\nCheck the step.',
    calls: [],
  });
  // OpenAI's reasoning summary is its thinking; a reasoning item without one returned none.
  const summary = [
    { type: 'summary_text', text: 'Plan.' },
    { type: 'summary_text', text: 'Act.' },
  ];
  expect(readReply(JSON.stringify(openaiReply(summary)))).toEqual({
    text: 'Done.',
    thinking: 'Plan.\n\nAct.',
    calls: [],
  });
  expect(readReply(JSON.stringify(openaiReply([]))).thinking).toBe('');
  // A reply that ran out of room while it thought wrote no text, and its thinking still shows.
  const cut = { ...ANTHROPIC, content: [ANTHROPIC.content[0]], stop_reason: 'max_tokens' };
  expect(readReply(JSON.stringify(cut)).text).toBe('');
});

test('a refusal is what the model wrote, and the tools a reply called are named in order', () => {
  const refused = { output: [{ type: 'message', content: [{ type: 'refusal', refusal: "I can't help." }] }] };
  expect(readReply(JSON.stringify(refused)).text).toBe("I can't help.");
  // Anthropic's refusal says why in its stop details, after whatever the reply wrote first.
  const why = { type: 'refusal', category: 'cyber', explanation: 'Safeguards flagged this message.' };
  const stopped = { content: [], stop_reason: 'refusal', stop_details: why };
  expect(readReply(JSON.stringify(stopped)).text).toBe('Safeguards flagged this message.');
  const begun = { ...stopped, content: [{ type: 'text', text: 'I will start by' }] };
  expect(readReply(JSON.stringify(begun)).text).toBe('I will start by\nSafeguards flagged this message.');

  const anthropic = {
    content: [
      { type: 'thinking', thinking: 'Look first.', signature: SIG },
      { type: 'tool_use', id: 't1', name: 'bash', input: { command: 'ls' } },
      { type: 'tool_use', id: 't2', name: 'str_replace_based_edit_tool', input: {} },
    ],
  };
  expect(readReply(JSON.stringify(anthropic))).toEqual({
    text: '',
    thinking: 'Look first.',
    calls: ['bash', 'str_replace_based_edit_tool'],
  });
  const openai = {
    output: [
      { type: 'function_call', name: 'bash', arguments: '{}' },
      { type: 'computer_call', action: { type: 'click', x: 1, y: 2 } },
    ],
  };
  expect(readReply(JSON.stringify(openai)).calls).toEqual(['bash', 'computer']);
});

test("other content is the text itself, a model's own JSON included", () => {
  expect(readReply('  Plain words.\n')).toEqual({ text: 'Plain words.', thinking: '', calls: [] });
  expect(readReply('{"answer": 42}')).toEqual({ text: '{"answer": 42}', thinking: '', calls: [] });
  expect(readReply('[1, 2]').text).toBe('[1, 2]');
  // A list under `content` is a response's only when every item names its type.
  for (const own of ['{"content": ["step one"]}', '{"content": [{"type": "text", "text": "a"}, "b"]}']) {
    expect(readReply(own).text).toBe(own);
  }
});

test('raw JSON leaves out what only the provider can read, also in a message that holds a response', () => {
  const redacted = {
    ...ANTHROPIC,
    content: [{ type: 'redacted_thinking', data: RED }, ...ANTHROPIC.content],
  };
  const replies = [redacted, openaiReply([{ type: 'summary_text', text: 'Plan it.' }]), openaiReply([])];
  const step = { messages: replies.map((reply) => ({ role: 'assistant', content: JSON.stringify(reply) })) };
  const raw = shownJson(step, 2);

  for (const sealed of [SIG, RED, ENC]) expect(raw).not.toContain(sealed);
  const [anthropic, ...openai] = JSON.parse(raw).messages.map(({ content }: { content: string }) =>
    JSON.parse(content),
  );
  expect(anthropic.content.slice(0, 2)).toEqual([
    { type: 'redacted_thinking', data: LEFT_OUT },
    { ...ANTHROPIC.content[0], signature: LEFT_OUT },
  ]);
  for (const reply of openai) expect(reply.output[0].encrypted_content).toBe(LEFT_OUT);
  // Claude Code's own events carry the same blocks, as the Logs tab shows them.
  const event = {
    type: 'assistant',
    message: { content: [{ type: 'redacted_thinking', data: RED }] },
  };
  expect(shownJson(event)).toBe(
    `{"type":"assistant","message":{"content":[{"type":"redacted_thinking","data":"${LEFT_OUT}"}]}}`,
  );
});

test('raw JSON with nothing only the provider can read is as recorded, to the character', () => {
  // A tool's own argument named signature is the model's work, and a float keeps its form.
  const content = '{"content":[{"type":"tool_use","input":{"signature":"def f(x)"}}],"score":1.0}';
  // A reasoning item that carries no encrypted reasoning has nothing to leave out.
  const unsealed = '{"output":[{"type":"reasoning","summary":[],"encrypted_content":null}],"score":1.0}';
  const step = {
    messages: [content, unsealed].map((text) => ({ role: 'assistant', content: text })),
    action: { signature: 'kept' },
  };

  expect(shownJson(step, 2)).toBe(JSON.stringify(step, null, 2));
});
