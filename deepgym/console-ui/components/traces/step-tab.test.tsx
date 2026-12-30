import { afterEach, expect, test } from 'bun:test';
import { share } from '@/lib/timing';
import { cleanup, click, fakeClipboard, render } from '@/test/dom';
import { action, detail, reply, screenSteps, step, usage } from '@/test/traces';
import { StepTab } from './step-tab';

afterEach(cleanup);

/** The value shown for the fact labelled `label`. */
const fact = (label: string) =>
  [...document.querySelectorAll('dt')].find((item) => item.textContent === label)?.nextElementSibling ?? null;
const section = (title: string) => document.querySelector(`section[aria-label="${title}"]`);
/** The line that opens and closes the step's raw JSON. */
const rawJson = () =>
  [...document.querySelectorAll('summary')].find((item) => item.textContent?.startsWith('Raw JSON'));

test('shows what the step recorded: its kind, where its time sits in the episode, the model, its tokens and its cost', async () => {
  const recorded = step(1, {
    messages: reply('Listing the folder.'),
    usage: usage({
      input_tokens: 12_000,
      cache_read_tokens: 300,
      cache_write_tokens: 45,
      output_tokens: 1500,
      reasoning_tokens: 200,
    }),
    cost_usd: 0.0421,
  });
  await render(<StepTab detail={detail('t', {}, [recorded])} selected={0} />);

  expect(document.querySelector('header')?.textContent).toBe('CommandStep 1, bash');
  // A second into the four of the episode, by its timestamp, for 40ms.
  const timing = section('Timing');
  expect(timing?.querySelector('h2')?.textContent).toBe('Timing40ms');
  // Drawn at its own stamp, so the start is the recorded one and nothing more is said.
  const stamp = new Date(recorded.timestamp);
  expect(fact('Start')?.textContent).toBe(`+1.0s at ${stamp.toLocaleTimeString()}`);
  expect(fact('Start')?.parentElement?.getAttribute('title')).toBe(stamp.toLocaleString());
  expect(fact('End')?.textContent).toBe('+1.0s');
  expect(timing?.querySelector<HTMLElement>('[data-bar]')?.style.width).toBe(share(40, 4000));
  // The time nothing measured is drawn in one place, the Info tab: here it is only the bar.
  expect(timing?.querySelectorAll('[data-bar]')).toHaveLength(1);
  expect(timing?.textContent).not.toContain('measured');
  expect(fact('Model')?.textContent).toBe('Qwen/Qwen3-8B');
  // Everything sent to the model counts as in: fresh input plus both cache kinds.
  expect(fact('Input tokens')?.textContent).toBe('12.3K');
  expect(fact('Input tokens')?.getAttribute('title')).toBe('12,000 input, 300 cache read, 45 cache write');
  expect(fact('Output tokens')?.textContent).toBe('1.5K');
  expect(fact('Output tokens')?.getAttribute('title')).toBe('1,500 output, 200 of them reasoning');
  expect(fact('Cost')?.textContent).toBe('$0.04');
  expect(fact('Exit code')?.textContent).toBe('0');
});

test('a start drawn away from the step stamp gives its own clock time and says how far the stamp is', async () => {
  // A single-turn job stamps its one step when grading ends: three seconds of work, stamped at the fourth.
  const stamp = new Date('2026-10-01T12:00:04Z');
  const job = detail('job', {}, [step(1, { timestamp: stamp.toISOString(), duration_ms: 3000 })]);
  const { rerender } = await render(<StepTab detail={job} selected={0} />);

  const began = new Date('2026-10-01T12:00:01Z');
  // No record holds 12:00:01: it is the stamp less the measured time, and the section says so.
  expect(fact('Start')?.textContent).toBe(`+1.0s at ${began.toLocaleTimeString()} (stamped 3.0s later)`);
  expect(fact('Start')?.parentElement?.getAttribute('title')).toBe(
    `The trace stamps this step ${stamp.toLocaleString()}. Its measured time does not fit there, so it is drawn where it can have begun, at ${began.toLocaleString()}.`,
  );
  expect(fact('End')?.textContent).toBe('+4.0s');

  // A step stamped before its episode started is drawn from the start, and its stamp is not hidden.
  const early = detail('early', {}, [step(1, { timestamp: '2026-10-01T11:59:58Z', duration_ms: 500 })]);
  await rerender(<StepTab detail={early} selected={0} />);
  expect(fact('Start')?.textContent).toBe(
    `+0ms at ${new Date('2026-10-01T12:00:00Z').toLocaleTimeString()} (stamped 2.0s earlier)`,
  );

  // Stamps written to the millisecond: by them an action that ends with its episode can seem to
  // end half a millisecond after it. That is no move to speak of, so the start is its stamp.
  const close = new Date('2026-10-01T12:00:03.100Z');
  const coarse = detail('coarse', { finished_at: '2026-10-01T12:00:03.150Z' }, [
    step(1, { timestamp: close.toISOString(), duration_ms: 50.5 }),
  ]);
  await rerender(<StepTab detail={coarse} selected={0} />);
  expect(fact('Start')?.textContent).toBe(`+3.1s at ${close.toLocaleTimeString()}`);
  expect(fact('Start')?.parentElement?.getAttribute('title')).toBe(close.toLocaleString());
});

test('the header names the kind of action, and leaves it out for an action of no kind', async () => {
  const { rerender } = await render(<StepTab detail={detail('t')} selected={1} />);
  expect(document.querySelector('header')?.textContent).toBe('FileStep 2, write_file');

  await rerender(<StepTab detail={detail('t')} selected={3} />);
  expect(document.querySelector('header')?.textContent).toBe('Step 4, done');

  await rerender(<StepTab detail={detail('cua', {}, screenSteps('cua'))} selected={3} />);
  expect(document.querySelector('header')?.textContent).toBe('ScreenStep 4, drag');
});

test('a step with no usage or cost, and a trace with no model, say not recorded, never 0', async () => {
  const bare = detail('t', {}, [step(1, { exit_code: null })]);
  bare.trace.provenance.agent.model = null;
  await render(<StepTab detail={bare} selected={0} />);

  expect(fact('Model')?.textContent).toBe('not recorded');
  expect(fact('Input tokens')?.textContent).toBe('not recorded');
  expect(fact('Output tokens')?.textContent).toBe('not recorded');
  expect(fact('Cost')?.textContent).toBe('not recorded');
  expect(fact('Exit code')?.textContent).toBe('none');
  expect(section('Messages')?.textContent).toContain('No messages recorded for this step.');
});

test('a later action of a reply points to the step that carries its tokens and cost', async () => {
  const first = step(1, {
    messages: reply('Two commands.'),
    usage: usage({ input_tokens: 900, output_tokens: 80 }),
    cost_usd: 0.002,
  });
  const { rerender } = await render(<StepTab detail={detail('t', {}, [first, step(2)])} selected={1} />);

  expect(fact('Input tokens')?.textContent).toBe('counted on step 1');
  expect(fact('Output tokens')?.textContent).toBe('counted on step 1');
  expect(fact('Cost')?.textContent).toBe('counted on step 1');
  expect(section('Messages')?.textContent).toContain('This action came from the reply on step 1.');

  // The reply has tokens but no cost (no rates were supplied): its cost is unknown, not elsewhere.
  await rerender(<StepTab detail={detail('t', {}, [{ ...first, cost_usd: null }, step(2)])} selected={1} />);
  expect(fact('Input tokens')?.textContent).toBe('counted on step 1');
  expect(fact('Cost')?.textContent).toBe('not recorded');
});

test('the step reward is its score, or says why there is none, never 0.00; a run with no step verifier has no such fact', async () => {
  const trace = detail('t');
  const { container, rerender } = await render(<StepTab detail={trace} selected={0} />);
  expect(fact('Step reward')?.textContent).toBe('0.50');
  expect(container.textContent).toContain('Step verifier: out.txt exists');

  // A step verifier ran on this trace but did not judge step 2.
  await rerender(<StepTab detail={trace} selected={1} />);
  expect(fact('Step reward')?.textContent).toBe('no step verdict');

  // No step verifier on the run: nothing on the tab speaks of step rewards.
  const plain = detail('plain');
  plain.trace.provenance.env.step_verifier_sha256 = null;
  await rerender(<StepTab detail={plain} selected={1} />);
  expect(fact('Exit code')).not.toBeNull();
  expect(fact('Step reward')).toBeNull();
  expect(container.textContent).not.toMatch(/step reward|0\.00/i);

  // A reward the trace recorded still shows, whatever the provenance says of the verifier.
  await rerender(<StepTab detail={plain} selected={0} />);
  expect(fact('Step reward')?.textContent).toBe('0.50');
});

test('every message of the step shows under its role, with its token note', async () => {
  await render(<StepTab detail={detail('t')} selected={0} />);

  const messages = [...(section('Messages')?.querySelectorAll('article') ?? [])];
  expect(messages.map((item) => item.getAttribute('aria-label'))).toEqual([
    'System message',
    'User message',
    'Assistant message',
  ]);
  expect(messages[0].textContent).toContain('You are a shell agent.');
  expect(messages[2].textContent).toContain('2 tokens, mean logprob -0.375');
  expect(messages[2].textContent).toContain('Making the file.');
});

test('each section copies its whole field, however long, and the raw JSON is the whole step', async () => {
  const copied = fakeClipboard();
  const output = Array.from({ length: 40 }, (_, line) => `line ${line + 1}`).join('\n');
  const failed = step(1, {
    action: action({ content: 'cat notes/out.txt\nexit 3' }),
    messages: [
      { role: 'user', content: 'Read the file.', token_ids: null, logprobs: null },
      { role: 'assistant', content: 'Reading it.', token_ids: null, logprobs: null },
    ],
    observation: { content: output, step: 1, done: false, screenshot: null, metadata: { exit_code: 3 } },
    exit_code: 3,
    error: 'Timed out after 30s',
  });
  await render(<StepTab detail={detail('t', {}, [failed])} selected={0} />);
  const copy = async (label: string) => {
    await click(document.querySelector(`button[aria-label="${label}"]`));
    return copied.mock.calls.at(-1)?.[0];
  };

  expect(await copy('Copy messages')).toBe('user: Read the file.\n\nassistant: Reading it.');
  expect(await copy('Copy action')).toBe('cat notes/out.txt\nexit 3');
  // Folded on screen to its first lines, copied whole.
  expect(section('Observation')?.textContent).toContain('Show all 40 lines');
  expect(await copy('Copy observation')).toBe(output);
  expect(await copy('Copy error')).toBe('Timed out after 30s');
  // Folded behind its summary, and not on the page, until asked for.
  expect(rawJson()?.textContent).toMatch(/^Raw JSON, \d+ lines$/);
  expect(document.querySelector('figure')).toBeNull();
  await click(rawJson());
  expect(await copy('Copy code')).toBe(JSON.stringify(failed, null, 2));
  await click(rawJson());
  expect(document.querySelector('figure')).toBeNull();
});

test("a model's reply shows its text, its thinking folded above it, and no signature anywhere", async () => {
  const copied = fakeClipboard();
  const response = {
    role: 'assistant',
    content: [
      { type: 'thinking', thinking: 'Sort first.\nThen merge.', signature: 'EqQBsignature' },
      { type: 'text', text: 'Here is the patch.' },
    ],
  };
  const answered = step(1, { messages: reply(JSON.stringify(response)) });
  const { container } = await render(<StepTab detail={detail('t', {}, [answered])} selected={0} />);

  const message = section('Messages')?.querySelector('article');
  const thinking = message?.querySelector('details');
  expect(thinking?.hasAttribute('open')).toBe(false);
  expect(thinking?.querySelector('summary')?.textContent).toBe('Thinking, 2 lines');
  expect(thinking?.textContent).toContain('Sort first.\nThen merge.');
  expect(message?.lastElementChild?.textContent).toBe('Here is the patch.');
  await click(rawJson());
  expect(container.innerHTML).not.toContain('EqQBsignature');
  await click(document.querySelector('button[aria-label="Copy messages"]'));
  expect(copied.mock.calls.at(-1)?.[0]).toBe('assistant: Here is the patch.');
  await click(document.querySelector('button[aria-label="Copy code"]'));
  expect(copied.mock.calls.at(-1)?.[0]).not.toContain('EqQBsignature');
});

test('a reply of tool calls alone names the tools where its text would be, in its copy too', async () => {
  const copied = fakeClipboard();
  const response = {
    content: [
      { type: 'thinking', thinking: 'List the files.', signature: 'EqQBsignature' },
      { type: 'tool_use', id: 't1', name: 'bash', input: { command: 'ls' } },
    ],
  };
  const answered = step(1, { messages: reply(JSON.stringify(response)) });
  await render(<StepTab detail={detail('t', {}, [answered])} selected={0} />);

  const message = section('Messages')?.querySelector('article');
  expect(message?.lastElementChild?.textContent).toBe('No text: it called bash.');
  expect(message?.textContent).not.toContain('(empty)');
  await click(document.querySelector('button[aria-label="Copy messages"]'));
  expect(copied.mock.calls.at(-1)?.[0]).toBe('assistant: No text: it called bash.');
});

test('a reply that wrote and called shows what it wrote, and only a reply is read as one', async () => {
  const response = JSON.stringify({
    content: [
      { type: 'text', text: 'Listing them.' },
      { type: 'tool_use', id: 't1', name: 'bash', input: { command: 'ls' } },
    ],
  });
  // A person's message that holds a response, as one pasted, shows as they wrote it.
  const messages = [{ ...reply(response)[0], role: 'user' as const }, ...reply(response)];
  await render(<StepTab detail={detail('t', {}, [step(1, { messages })])} selected={0} />);

  const [pasted, answer] = section('Messages')?.querySelectorAll('article') ?? [];
  expect(pasted?.lastElementChild?.textContent).toBe(response);
  expect(answer?.lastElementChild?.textContent).toBe('Listing them.');
});

test('a step that failed before observing says so, and has nothing to copy there', async () => {
  const failed = step(1, { error: 'sandbox died', observation: null, exit_code: null });
  await render(<StepTab detail={detail('t', {}, [failed])} selected={0} />);

  expect(section('Error')?.textContent).toContain('sandbox died');
  expect(section('Observation')?.textContent).toContain(
    'No observation: the step failed before producing one',
  );
  expect(document.querySelector('button[aria-label="Copy observation"]')).toBeNull();
});

test('an action shows its kind, then its command or its arguments as JSON', async () => {
  const trace = detail('t', {}, [
    step(1, { action: action({ action_type: 'click', x: 407, y: 179 }) }),
    step(2, { action: action({ action_type: 'done' }) }),
  ]);
  const copied = fakeClipboard();
  const { rerender } = await render(<StepTab detail={trace} selected={0} />);
  expect(section('Action')?.querySelector('p')?.textContent).toBe('click');
  await click(document.querySelector('button[aria-label="Copy action"]'));
  expect(copied.mock.calls.at(-1)?.[0]).toBe(JSON.stringify({ x: 407, y: 179 }, null, 2));

  // Done has no arguments: its kind is all there is to show and to copy.
  await rerender(<StepTab detail={trace} selected={1} />);
  expect(section('Action')?.textContent).not.toContain('{');
  await click(document.querySelector('button[aria-label="Copy action"]'));
  expect(copied.mock.calls.at(-1)?.[0]).toBe('done');
});

test('a trace with no steps is one line that names the next action', async () => {
  const { container } = await render(<StepTab detail={detail('empty', {}, [])} selected={0} />);

  // The shared empty line: what is missing, then the next action.
  expect(container.textContent).toBe(
    'No step to showThis trace recorded no actions. Open the Logs tab to see why.',
  );
});
