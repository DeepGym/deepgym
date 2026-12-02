import { expect, test } from 'bun:test';
import { action, detail, STEPS, step, UNJUDGED } from '@/test/traces';
import {
  fileHistory,
  fileTree,
  folderIds,
  logSections,
  nextFailedStep,
  screenFrames,
  stepFailure,
  traceStepTone,
  whyNoVerdict,
  writeAt,
} from './trace';

test('a step fails on its error, a rejection or a non-zero exit code', () => {
  expect(stepFailure(step(1))).toBeNull();
  expect(stepFailure(step(1, { error: 'SandboxError: gone' }))).toBe('SandboxError: gone');
  expect(stepFailure(step(1, { applied: false }))).toBe('The session rejected this action');
  expect(stepFailure(step(1, { exit_code: 2 }))).toBe('Exited with code 2');
});

test('steps are toned by failure first, then reward band, then a step verifier with no verdict', () => {
  expect(traceStepTone(step(1, { reward: 0.9, exit_code: 1 }))).toBe('error');
  expect(traceStepTone(step(1, { reward: 0.9 }))).toBe('good');
  expect(traceStepTone(step(1, { reward: 0.6 }))).toBe('warn');
  expect(traceStepTone(step(1, { reward: 0 }))).toBe('bad');
  expect(traceStepTone(step(1, { step_verifier: { error_type: 'verifier_error' } }))).toBe('unscored');
  expect(traceStepTone(step(1))).toBe('neutral');
});

test('file writes group by path, each diffed against the last applied write before it', () => {
  const rejected = step(5, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'bad' }),
    applied: false,
  });
  const after = step(6, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'three' }),
  });
  const [plan] = fileHistory([...STEPS, rejected, after]);

  expect(plan.path).toBe('notes/plan.md');
  expect(plan.writes.map(({ step, before, applied }) => [step, before, applied])).toEqual([
    [2, null, true],
    [3, 'step one', true],
    [5, 'step two', false],
    [6, 'step two', true],
  ]);
  // A step's own write shows at it, even rejected; otherwise the last applied write so far.
  expect(writeAt(plan.writes, 1)).toBeNull();
  expect(writeAt(plan.writes, 4)?.step).toBe(3);
  expect(writeAt(plan.writes, 5)?.step).toBe(5);
});

test('written files nest into folders in the order first written', () => {
  const write = (index: number, path: string) =>
    step(index, { action: action({ action_type: 'write_file', path, content: '' }) });
  const tree = fileTree(fileHistory([write(1, 'src/a/x.py'), write(2, 'README.md'), write(3, 'src/b.py')]));

  expect(tree.map((node) => node.id)).toEqual(['src/', 'README.md']);
  expect(tree[0].children.map((node) => node.id)).toEqual(['src/a/', 'src/b.py']);
  expect(tree[0].children[0].children[0].history?.path).toBe('src/a/x.py');
  expect(folderIds(tree)).toEqual(['src/', 'src/a/']);
});

test('screen frames are the initial observation and each step that has a screenshot', () => {
  const trace = detail('t').trace;
  expect(screenFrames(trace)).toEqual([]);
  const shot = (index: number) => ({
    content: '',
    step: index,
    done: false,
    screenshot: `/s/${index}`,
    metadata: null,
  });
  const shown = {
    ...trace,
    initial_observation: shot(0),
    steps: STEPS.map((item, i) => ({ ...item, observation: i === 1 ? shot(2) : item.observation })),
  };
  expect(screenFrames(shown)).toEqual([0, 2]);
});

test('a trace without a verdict says why, never calls it failed, and never claims a crash it cannot see', () => {
  expect(whyNoVerdict(detail('t'))).toBeNull();
  expect(whyNoVerdict(detail('t', { verdict: 'fail', passed: false, score: 0 }))).toBeNull();
  const unjudged = whyNoVerdict(detail('t', UNJUDGED));
  expect(unjudged).toStartWith('No verdict (provider_error)');
  expect(unjudged).not.toContain('0.00');
  const running = detail('t', { ...UNJUDGED, status: 'incomplete', error_type: null, finished_at: null });
  expect(whyNoVerdict(running)).toStartWith('No end event yet: the episode is still running, or');
  expect(whyNoVerdict(running)).not.toContain('crashed');
  expect(whyNoVerdict({ ...running, finished_at: '2026-10-01T12:00:04Z' })).toStartWith('Not scored:');
});

test('logs hold every error, verifier output, step verifier result, CLI event and extra metadata in full', () => {
  const long = 'x'.repeat(50_000);
  const trace = {
    ...detail('t', { error: 'RuntimeError: policy crashed' }).trace,
    steps: [
      step(1, {
        error: long,
        step_verifier: { score: 0.5 },
        action: action({ action_type: 'cli', content: 'claude -p hi', events: [{ type: 'tool_use' }] }),
        observation: {
          content: '',
          step: 1,
          done: false,
          screenshot: null,
          metadata: { exit_code: 0, url: '/x' },
        },
      }),
      step(2),
    ],
  };

  const sections = logSections(trace);

  expect(sections.map((section) => section.title)).toEqual([
    'episode error',
    'final verifier output',
    'step 1 error',
    'step 1 step verifier',
    'step 1 cli events',
    'step 1 observation metadata',
  ]);
  expect(sections[2].text).toBe(long);
  expect(sections[4].text).toBe('{"type":"tool_use"}');
  expect(JSON.parse(sections[5].text)).toEqual({ url: '/x' });
});

test('jumps to the next or previous failed step, wrapping around the ends', () => {
  const steps = [step(1), step(2, { exit_code: 1 }), step(3), step(4, { error: 'boom' })];
  expect(nextFailedStep(steps, 0, 1)).toBe(1);
  expect(nextFailedStep(steps, 1, 1)).toBe(3);
  expect(nextFailedStep(steps, 3, 1)).toBe(1);
  expect(nextFailedStep(steps, 3, -1)).toBe(1);
  expect(nextFailedStep(steps, 0, -1)).toBe(3);
  expect(nextFailedStep([step(1)], 0, 1)).toBeNull();
});
