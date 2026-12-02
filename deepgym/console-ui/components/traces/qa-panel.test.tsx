import { afterEach, expect, mock, test } from 'bun:test';
import type { TraceFinding, TraceQA } from '@/lib/types';
import { button, cleanup, click, fakeFetch, render } from '@/test/dom';
import { QAPanel } from './qa-panel';

afterEach(cleanup);

const CHECKS: TraceQA['checks'] = [
  'grader_tampering',
  'faked_verdict',
  'suspicious_success',
  'no_verdict',
  'truncation',
];

const finding = (extra: Partial<TraceFinding>): TraceFinding => ({
  check: 'grader_tampering',
  severity: 'high',
  step: 2,
  message: 'Deleted tests/test_app.py (test files the grading may run).',
  evidence: 'rm -f tests/test_app.py',
  ...extra,
});

const qa = (findings: TraceFinding[]) =>
  Response.json({ trace_id: 't1', checks: CHECKS, findings } satisfies TraceQA);

const section = (label: string) => document.querySelector(`section[aria-label="${label} findings"]`);

test('runs the checks on demand and groups findings by severity, each linking to its step', async () => {
  const requests: { url: string; init?: RequestInit }[] = [];
  fakeFetch((url, init) => {
    requests.push({ url, init });
    return qa([
      finding({}),
      finding({
        check: 'no_verdict',
        severity: 'info',
        step: null,
        message: 'The sandbox failed, so the verifier could not judge the episode.',
        evidence: 'error_type: sandbox_error; exit code 1',
      }),
    ]);
  });
  const onSelectStep = mock((_index: number) => {});
  await render(<QAPanel traceId="t1" onSelectStep={onSelectStep} />);
  expect(requests).toEqual([]);
  expect(document.body.textContent).toContain('no model is called');

  await click(button('Run checks'));

  expect(requests.map(({ url, init }) => [url, init?.method, init?.body])).toEqual([
    ['/api/trace-files/t1/qa', 'POST', '{}'],
  ]);
  expect(section('High')?.textContent).toContain('rm -f tests/test_app.py');
  expect(section('Medium')).toBeNull();
  expect(section('Info')?.textContent).toContain('error_type: sandbox_error');
  expect(section('Info')?.querySelector('button')).toBeNull();
  await click(button('Step 2'));
  expect(onSelectStep.mock.calls).toEqual([[2]]);
  expect(button('Run again')).toBeDefined();
});

test('no findings says which checks ran, and that this is not proof', async () => {
  fakeFetch(() => qa([]));
  await render(<QAPanel traceId="t1" onSelectStep={() => {}} />);

  await click(button('Run checks'));

  const text = document.body.textContent ?? '';
  expect(text).toContain('No findings');
  expect(text).toContain('grader tampering, faked verdicts, suspicious success, missing verdict, truncation');
  expect(text).toContain('not proof the episode is clean');
});

test('a failed run shows why', async () => {
  fakeFetch(() => Response.json({ detail: 'Trace t1 not found' }, { status: 404 }));
  await render(<QAPanel traceId="t1" onSelectStep={() => {}} />);

  await click(button('Run checks'));

  expect(document.querySelector('[role="alert"]')?.textContent).toBe('Trace t1 not found');
});

test('another trace starts with no findings, and a late answer for the old one is dropped', async () => {
  const held = fakeFetch();
  const { rerender } = await render(<QAPanel traceId="t1" onSelectStep={() => {}} />);
  await click(button('Run checks'));
  expect(button('Running checks')?.disabled).toBe(true);

  await rerender(<QAPanel traceId="t2" onSelectStep={() => {}} />);
  await held[0].reply(qa([finding({})]));

  expect(button('Run checks')?.disabled).toBe(false);
  expect(section('High')).toBeNull();
});
