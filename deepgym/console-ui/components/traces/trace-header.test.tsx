import { afterEach, expect, test } from 'bun:test';
import {
  breadcrumb,
  button,
  cleanup,
  click,
  fakeClipboard,
  fakeFetch,
  pageText,
  render,
  settle,
} from '@/test/dom';
import { check, report } from '@/test/qa';
import { bar, gate, show } from '@/test/trace-header';
import { detail, result, step, UNJUDGED, usage } from '@/test/traces';
import { TraceHeader } from './trace-header';

afterEach(cleanup);

/** What the headline calls the environment `id`, on its link to the traces of that environment. */
const environmentLink = (id: string) =>
  document.querySelector(`a[href^="/traces"][href$="?environment=${id}"]`)?.textContent;

test('a graded trace reads as one line: its model, environment, verdict, steps, time and cost', async () => {
  const trace = detail('graded');
  trace.trace.usage = usage({ input_tokens: 1200, output_tokens: 300, cache_read_tokens: 500 });
  trace.trace.cost_usd = 0.0123;

  await show(trace, {
    reports: [report('write_notes', [check('reference_passes', 'pass'), check('stub_fails', 'pass')])],
  });

  expect(document.querySelector('h1')?.textContent).toBe('Qwen/Qwen3-8B');
  // The bar's gap sets the name apart from the facts, and a separator each fact from the next.
  expect(bar()).toContain('Qwen/Qwen3-8Bwrite_notes·pass1.00·4 steps·4.0s·$0.01');
  expect(pageText()).toContain('Write hello to notes/out.txt, then finish.');
  expect(gate()).toBe('QA passed');
  // Who ran it and what it used in full are a click away, in Provenance and the Info tab.
  expect(pageText()).not.toContain('react-shell');
  expect(pageText()).not.toMatch(/tokens|Tokens/);
});

test('the line says how many steps failed, and nothing of failures when none did', async () => {
  await show(
    detail('t', { steps: 3 }, [
      step(1),
      step(2, { exit_code: 1 }),
      step(3, { error: 'sandbox died', observation: null }),
    ]),
  );
  // A command that exited non-zero ran: it is no failed step.
  expect(bar()).toContain('·3 steps, 1 failed·');

  cleanup();
  await show(detail('clean', { steps: 1 }, [step(1)]));
  expect(bar()).toContain('·1 step·');
  expect(bar()).not.toContain('failed');
});

test('a separator ends the fact before it, so a line of a wrapped bar never starts with one', async () => {
  const trace = detail('graded');
  trace.trace.usage = usage({ input_tokens: 1200, output_tokens: 300 });
  trace.trace.cost_usd = 0.0123;

  await show(trace);

  // The bar wraps between facts only, and each separator is the last part of the fact before it.
  const separators = [...document.querySelectorAll('header span[aria-hidden]')].filter(
    (item) => item.textContent === '·',
  );
  expect(separators.map((item) => item.previousSibling?.textContent)).toEqual([
    'write_notes',
    'pass1.00',
    '4 steps',
    '4.0s',
  ]);
  expect(separators.map((item) => item.nextSibling?.textContent ?? null)).toEqual([null, null, null, null]);
});

test('a judged trace gives the task alone under the bar: no line says why it has no verdict', async () => {
  const trace = detail('judged', { verdict: 'fail', passed: false, score: 0, error_type: 'verifier_error' });
  trace.trace.result = result({ ...trace.trace.result, output: 'ValueError: no rows' });
  await show(trace, { reports: [] });

  expect(bar()).toContain('·fail');
  expect(pageText()).not.toMatch(/no verdict|ValueError/i);
  // No QA report for the environment: the bar says nothing of the gate.
  expect(bar()).not.toContain('QA');
});

test('a trace with no result yet reads running: no verdict, no time, no "incomplete" and no crash', async () => {
  const live = detail('live', {
    ...UNJUDGED,
    status: 'incomplete',
    error_type: null,
    finished_at: null,
    duration_ms: null,
    error: 'trace ended before the episode was closed (process crashed or was killed?)',
  });

  await show(live);

  // The API opens a trace with no result only while its job runs it. No end, so no length: the
  // line goes from the steps to what is left.
  expect(bar()).toContain('·running·4 steps');
  expect(bar()).not.toMatch(/4 steps·[\d.]+m?s/);
  expect(pageText().toLowerCase()).not.toContain('verdict');
  expect(pageText()).not.toContain('incomplete');
  expect(pageText()).not.toContain('No end event');
  expect(pageText()).not.toContain('crashed');
});

test('a trace that ended and is never graded, as the session of a build, reads not graded', async () => {
  await show(detail('session', { ...UNJUDGED, status: 'incomplete', error_type: null }));

  expect(bar()).toMatch(/·not graded·4 steps·[\d.]+m?s/);
  expect(pageText()).not.toMatch(/running|no verdict|fail/i);
});

test('the top bar holds no id: the trace id is on its copy button, and the trail leads back to the list', async () => {
  const writeText = fakeClipboard();

  await show(detail('0a1b2c3d4e5f67890'));

  const trail = [...(breadcrumb()?.querySelectorAll('a') ?? [])];
  expect(trail.map((link) => [link.textContent, link.getAttribute('href')])).toEqual([
    ['Traces', '/traces/'],
  ]);
  // The environment in the line leads to its traces.
  expect(environmentLink('write_notes')).toBe('write_notes');
  expect(pageText()).not.toContain('0a1b2c3d');
  await click(document.querySelector('button[aria-label="Copy trace id"]'));
  expect(writeText).toHaveBeenLastCalledWith('0a1b2c3d4e5f67890');
});

test('the environment goes by the title the server gives the run, and a raw id never stands in for a name', async () => {
  const id = '4de54231-e4b5-49e3-b2ba-61a0bec721c0';
  const link = () => environmentLink(id);

  await show(detail('named', { environment: id, title: 'OSWorld: Fill a ramp and join values' }));
  expect(link()).toBe('OSWorld: Fill a ramp and join values');
  expect(pageText()).not.toContain(id);

  // The server's title falls back to the recorded name: an id is no name.
  cleanup();
  await show(detail('untitled', { environment: id, title: id }));
  expect(link()).toBe('unnamed environment');
  expect(pageText()).not.toContain(id);

  // The line is drawn with the page: it asks for nothing more, so no fact moves after.
  cleanup();
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return Response.json([]);
  });
  await render(<TraceHeader detail={detail('listed', { title: 'Write Notes' })} tabs={null} />);
  expect(bar()).toContain('Qwen/Qwen3-8BWrite Notes·pass1.00·4 steps·4.0s');
  await settle();
  expect(requested).toEqual(['/api/qa?environment=write_notes']);
});

test('a run with no model goes by its agent in plain words, never its class path', async () => {
  await show(detail('scripted', { model: null, agent: 'scripted-shell' }));
  expect(document.querySelector('h1')?.textContent).toBe('scripted-shell');

  cleanup();
  await show(detail('classed', { model: null, agent: 'deepgym.agents.OpenAIComputerAgent' }));
  expect(document.querySelector('h1')?.textContent).toBe('OpenAI computer use');
  expect(pageText()).not.toContain('deepgym.agents');

  // A class the library does not know goes by its class alone.
  cleanup();
  await show(detail('own', { model: null, agent: 'my_pkg.agents.ReactAgent' }));
  expect(document.querySelector('h1')?.textContent).toBe('ReactAgent');

  // With a model the page is named for it, and the class path stays in Provenance and Info.
  cleanup();
  await show(detail('modelled', { model: 'gpt-6-astra', agent: 'deepgym.agents.OpenAIComputerAgent' }));
  expect(document.querySelector('h1')?.textContent).toBe('gpt-6-astra');
  expect(pageText()).not.toContain('OpenAIComputerAgent');
});

test('the task is one line that opens to the whole prompt, with Copy', async () => {
  const writeText = fakeClipboard();
  const trace = detail('long');
  trace.trace.task = 'Fill the ramp.\nThen join the values in column C.';

  await show(trace);

  const task = document.querySelector('details');
  expect(task?.open).toBe(false);
  expect(task?.querySelector('summary')?.className).toContain('truncate');
  await click(document.querySelector('button[aria-label="Copy task"]'));
  expect(writeText).toHaveBeenLastCalledWith('Fill the ramp.\nThen join the values in column C.');
});

test('a task in Markdown reads as words on its line and as prose once open, and copies as written', async () => {
  const writeText = fakeClipboard();
  const trace = detail('markdown');
  const source = '# Fill the **ramp**\n\nJoin the values in `C`:\n\n- one\n- two';
  trace.trace.task = source;

  await show(trace);

  const task = document.querySelector('details');
  expect(task?.querySelector('summary')?.textContent).toBe('Task Fill the ramp');
  // Open: a heading, a list and code as the page shows them, no mark left as text.
  const prose = task?.querySelector('summary')?.nextElementSibling;
  expect(prose?.querySelectorAll('li')).toHaveLength(2);
  expect(prose?.querySelector('code')?.textContent).toBe('C');
  expect(prose?.textContent).not.toMatch(/[#*`]/);
  await click(document.querySelector('button[aria-label="Copy task"]'));
  expect(writeText).toHaveBeenLastCalledWith(source);
});

test('the provenance popover lists each hash with Copy, and says what is missing', async () => {
  const writeText = fakeClipboard();
  const trace = detail('graded');
  trace.trace.provenance.env.step_verifier_sha256 = null;

  await show(trace);
  expect(document.querySelector('[role="dialog"]')).toBeNull();
  await click(button('Provenance'));

  const popover = document.querySelector('[role="dialog"]');
  expect(popover?.textContent).toContain(`Environment${'e'.repeat(64)}`);
  expect(popover?.textContent).toContain(`Verifier${'v'.repeat(64)}`);
  expect(popover?.textContent).toContain('Step verifiernone: no step verifier ran');
  expect(popover?.textContent).toContain('Image digestnot resolved: local session');
  expect(popover?.textContent).toContain('DeepGym0.6.2 (abc54173)');
  // A missing value has nothing to copy.
  expect(document.querySelector('button[aria-label="Copy step verifier"]')).toBeNull();

  await click(document.querySelector('button[aria-label="Copy task"]'));
  expect(writeText).toHaveBeenLastCalledWith('t'.repeat(64));
  // The last line copies the whole record, and says so in words beside its button.
  expect(popover?.textContent).toEndWith('The whole record, as JSON');
  await click(document.querySelector('button[aria-label="Copy provenance JSON"]'));
  expect(JSON.parse(writeText.mock.calls.at(-1)?.[0] ?? '')).toEqual(trace.trace.provenance);
});
