import { afterEach, expect, test } from 'bun:test';
import '@/test/navigation';
import type { QAReport, TraceDetail } from '@/lib/types';
import {
  breadcrumb,
  button,
  cleanup,
  click,
  fakeClipboard,
  fakeFetch,
  nameAccount,
  pageText,
  render,
  settle,
} from '@/test/dom';
import { check, report } from '@/test/qa';
import { detail, result, step, UNJUDGED, usage } from '@/test/traces';
import { TraceHeader } from './trace-header';

afterEach(cleanup);

/** What the server answers the header with; a route left out fails. */
interface Served {
  reports?: QAReport[];
}

/** Render the header of `trace` against a server that answers with `served`. */
async function show(trace: TraceDetail, { reports }: Served = {}) {
  fakeFetch((url) => {
    if (url === `/api/qa?environment=${trace.environment}` && reports) return Response.json(reports);
    return Response.json({ detail: 'store unreadable' }, { status: 500 });
  });
  await render(<TraceHeader detail={trace} tabs={null} />);
  await settle();
}

/** The top bar as it reads from its first word to its last: the trail, the headline, then the actions. */
const bar = () => document.querySelector('header div')?.textContent ?? '';

/**
 * The QA gate link, to the report page of the trace's environment (Next drops the trailing slash of
 * its path outside a build).
 */
const gate = () => document.querySelector('a[href^="/qa/detail"][href$="?env=write_notes"]')?.textContent;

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
  expect(bar()).toContain('Qwen/Qwen3-8B·write_notes·pass1.00·4 steps·4.0s·$0.01');
  expect(pageText()).toContain('Write hello to notes/out.txt, then finish.');
  expect(gate()).toBe('QA gate pass');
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
  expect(bar()).toContain('·3 steps, 2 failed·');

  cleanup();
  await show(detail('clean', { steps: 1 }, [step(1)]));
  expect(bar()).toContain('·1 step·');
  expect(bar()).not.toContain('failed');
});

test('a trace nothing judged reads "no verdict" with the reason under the task, never a 0 or a fail', async () => {
  await show(detail('crashed', UNJUDGED), { reports: [] });

  expect(bar()).toContain('·no verdictprovider_error·4 steps·');
  expect(pageText()).toContain('No verdict provider_error: Not graded: model unreachable');
  expect(pageText()).not.toMatch(/0\.00|\bfail|Failed/);
  // No QA report for the environment: the gate says so instead of showing a verdict.
  expect(gate()).toBe('QA gate not run');
});

test('the reason quotes the first line of what the verifier printed and counts the rest: the header never holds the whole output', async () => {
  const trace = detail('crashed', { ...UNJUDGED, error_type: 'verifier_error' });
  const frames = Array.from({ length: 40 }, (_, at) => `  File "verifier.py", line ${at + 1}, in check`);
  trace.trace.result = result({
    ...trace.trace.result,
    output: ['Traceback (most recent call last):', ...frames, 'ValueError: no rows'].join('\n'),
  });
  await show(trace);

  const reason = 'verifier_error: Traceback (most recent call last): (41 more lines on the Grade tab)';
  // What a program printed can hold a path longer than the page: the line breaks inside it.
  const line = [...document.querySelectorAll('p')].find((item) => item.textContent?.endsWith(reason));
  expect(line?.className).toContain('break-words');
  expect(pageText()).not.toContain('ValueError');
});

test('the reason is cut after the account is hidden, so no half of a home folder shows', async () => {
  nameAccount('/Users/ann', 'ann');
  const trace = detail('crashed', { ...UNJUDGED, error_type: 'verifier_error' });
  // The home folder runs past the 100th character, where the reason is cut.
  const output = `${'x'.repeat(90)} /Users/ann/gym/verifier.py: no rows`;
  trace.trace.result = result({ ...trace.trace.result, output });
  await show(trace);

  expect(pageText()).toContain(`${'x'.repeat(90)} ~/gym/ver... (17 more characters on the Grade tab)`);
  expect(pageText()).not.toContain('/Users/an');
});

test('a trace with no end event says it is not ended once, gives no time, and claims neither running nor a crash', async () => {
  const live = detail('live', {
    ...UNJUDGED,
    status: 'incomplete',
    error_type: null,
    finished_at: null,
    duration_ms: null,
    error: 'trace ended before the episode was closed (process crashed or was killed?)',
  });

  await show(live);

  expect(pageText()).toContain('No verdict No end event yet: the episode is still running, or');
  expect(pageText().split('No end event yet').length - 1).toBe(1);
  // No end, so no length: the line goes from the steps to what is left.
  expect(bar()).toContain('·no verdict·4 steps');
  expect(bar()).not.toMatch(/4 steps·[\d.]+m?s/);
  expect(bar()).toContain('incomplete');
  expect(pageText()).not.toContain('crashed');
});

test('cost reads "incomplete" when some model call reported no usage, never a sum that passes for the bill', async () => {
  const trace = detail('partial');
  trace.trace.usage = usage({ input_tokens: 900, output_tokens: 100 });
  trace.trace.usage_complete = false;
  trace.trace.cost_usd = 0.5;

  await show(trace);

  expect(bar()).toContain('·4.0s·cost incomplete');
  expect(bar()).not.toContain('$');
  const cost = [...document.querySelectorAll('span')].find((item) => item.textContent === 'cost incomplete');
  expect(cost?.title).toBe('Some model calls reported no usage, so part of the bill is unknown');
});

test('a cost that was never recorded is left out or says so, instead of reading 0', async () => {
  // No usage at all: the trace knows of nothing that was billed.
  await show(detail('bare'));
  expect(bar()).toContain('·4.0s');
  expect(bar()).not.toMatch(/cost|\$/);

  cleanup();
  const unpriced = detail('unpriced');
  unpriced.trace.usage = usage({ input_tokens: 10, output_tokens: 5 });
  await show(unpriced);
  expect(bar()).toContain('·4.0s·cost not recorded');
  const cost = [...document.querySelectorAll('span')].find(
    (item) => item.textContent === 'cost not recorded',
  );
  expect(cost?.title).toBe('No token prices were supplied for this run');
});

test('a stored QA pass that no shortcut check backs reads inconclusive, never pass', async () => {
  const unprobed = [check('reference_passes', 'pass'), check('stub_fails', 'skip')];
  // The server stores it as a pass: a skipped check counts only when nothing else ran.
  await show(detail('graded'), { reports: [report('write_notes', unprobed)] });

  expect(gate()).toBe('QA gate inconclusive');
});

test('a QA route that fails says the gate is unavailable and leaves the rest of the header', async () => {
  await show(detail('graded'));

  // Words alone, with the error on hover: a note takes no icon.
  const note = [...document.querySelectorAll('span')].find(
    (item) => item.textContent === 'QA gate unavailable',
  );
  expect(note?.title).toContain('store unreadable');
  expect(note?.querySelector('svg')).toBeNull();
  expect(bar()).toContain('pass1.00');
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
  expect(bar()).toContain('Qwen/Qwen3-8B·Write Notes·pass1.00·4 steps·4.0s');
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
