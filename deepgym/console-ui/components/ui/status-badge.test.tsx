import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { GLOSSARY, renderExplained, tipOnFocus } from '@/test/glossary';
import { ScoreBar } from './score-bar';
import { RunVerdictBadge, StatusBadge, VerdictBadge } from './status-badge';

afterEach(cleanup);

/** Reads as a zero score or as a failure. */
const ZERO_OR_FAILED = /\b0(\.0+)?\b|fail/i;

test('a missing verdict never renders as 0 or as failed, whichever component shows it', async () => {
  const noVerdict = { passed: null, has_verdict: false, error_type: 'sandbox_error' } as const;
  const shown = [
    <VerdictBadge key="verdict" verdict={noVerdict} />,
    <RunVerdictBadge
      key="completed"
      run={{ status: 'completed', passed: null, has_verdict: false, error_type: 'verifier_error' }}
    />,
    <RunVerdictBadge
      key="raised"
      run={{ status: 'failed', passed: null, has_verdict: false, error_type: 'sandbox_error' }}
    />,
    // The verifier exited with its error code and named no error type: still no verdict.
    <RunVerdictBadge
      key="unnamed"
      run={{ status: 'completed', passed: null, has_verdict: false, error_type: null }}
    />,
    // Its verdict not known yet: the pass badge shows a dash.
    <VerdictBadge key="pass" verdict={{ passed: null, has_verdict: null, error_type: null }} />,
    <ScoreBar key="score" score={null} />,
  ];
  for (const ui of shown) {
    const { container } = await render(ui);
    expect(container.textContent).not.toMatch(ZERO_OR_FAILED);
    cleanup();
  }
});

test('no verdict is named with its reason, and a judged zero still reads as a zero that failed', async () => {
  const unjudged = await render(
    <RunVerdictBadge
      run={{ status: 'failed', passed: null, has_verdict: false, error_type: 'sandbox_error' }}
    />,
  );
  expect(unjudged.container.textContent).toBe('no verdictsandbox_error');
  // The reason is not in the error colour: the run was not graded, it did not fail.
  expect(unjudged.container.querySelector('.text-text-error-primary')).toBeNull();

  const judged = await render(
    <>
      <RunVerdictBadge run={{ status: 'completed', passed: false, has_verdict: true, error_type: null }} />
      <ScoreBar score={0} />
    </>,
  );
  expect(judged.container.textContent).toBe('fail0.00');
});

test('a score bar takes the color of the verdict beside it, and the band of its score without one', async () => {
  const fill = (container: HTMLElement) =>
    container
      .querySelector('[aria-hidden] > div')
      ?.className.split(' ')
      .find((name) => name.startsWith('bg-'));

  // A mean score has no verdict of its own: 0.40 is in the lowest band.
  expect(fill((await render(<ScoreBar score={0.4} />)).container)).toBe('bg-verdict-fail-solid');
  // Beside a "partial" badge the same 0.40 is amber, and beside a "fail" a 0.85 is red.
  expect(fill((await render(<ScoreBar score={0.4} tone="warn" />)).container)).toBe(
    'bg-verdict-partial-solid',
  );
  expect(fill((await render(<ScoreBar score={0.85} tone="bad" />)).container)).toBe('bg-verdict-fail-solid');
  expect(fill((await render(<ScoreBar score={0.6} tone="good" />)).container)).toBe('bg-verdict-pass-solid');
});

test('a run that did not pass reads partial, in amber, only where the page says it earned part of the score', async () => {
  const verdict = { passed: false, has_verdict: true, error_type: null } as const;
  const partial = await render(<VerdictBadge verdict={verdict} partial />);
  expect(partial.container.textContent).toBe('partial');
  expect(partial.container.querySelector('[data-tone]')?.getAttribute('data-tone')).toBe('warning');

  // Without the page's word it is the verifier's own: a fail.
  const plain = await render(<VerdictBadge verdict={verdict} />);
  expect(plain.container.textContent).toBe('fail');
  // A pass and a run nothing judged are never partial, whatever the page says.
  const passed = await render(<VerdictBadge verdict={{ ...verdict, passed: true }} partial />);
  expect(passed.container.textContent).toBe('pass');
  const unjudged = await render(
    <VerdictBadge verdict={{ passed: null, has_verdict: false, error_type: 'sandbox_error' }} partial />,
  );
  expect(unjudged.container.textContent).toBe('no verdictsandbox_error');
});

test("a verdict's reason keeps its name and says in its tooltip what it means for a run with that verdict", async () => {
  await renderExplained(
    <>
      <VerdictBadge verdict={{ passed: false, has_verdict: true, error_type: 'solution_error' }} />
      <VerdictBadge verdict={{ passed: null, has_verdict: false, error_type: 'patch_apply_failed' }} />
    </>,
  );
  const { solution_error, patch_apply_failed } = GLOSSARY.error_types;

  expect(await tipOnFocus('solution_error')).toBe(`solution_error: ${solution_error.verdict}`);
  // A model fault without a verdict: the verifier failed, and nothing was graded as a fail.
  const unjudged = await tipOnFocus('patch_apply_failed');
  expect(unjudged).toBe(`patch_apply_failed: ${patch_apply_failed.no_verdict}`);
  expect(unjudged).not.toContain('graded as a fail');
});

test('one request for the words, however many badges; a reason the glossary does not list stands alone', async () => {
  const { container, requested } = await renderExplained(
    ['timeout', 'provider_error', 'verifier_error', 'my_verifier_said_no'].map((type) => (
      <VerdictBadge key={type} verdict={{ passed: null, has_verdict: false, error_type: type }} />
    )),
  );

  expect(requested).toEqual(['/api/glossary']);
  expect(await tipOnFocus('timeout')).toStartWith('timeout: ');
  // A verifier's own name: no control, no tip, and whole on hover where the badge cuts it.
  expect(await tipOnFocus('my_verifier_said_no')).toBeUndefined();
  expect(container.querySelector('[title="my_verifier_said_no"]')?.className).toContain('truncate');
});

test('inside a link a reason is its name alone, since no control may go in a link', async () => {
  const { container } = await renderExplained(
    <RunVerdictBadge
      run={{ status: 'completed', passed: false, has_verdict: true, error_type: 'solution_error' }}
      inLink
    />,
  );

  expect(container.textContent).toBe('failsolution_error');
  expect(container.querySelector('button')).toBeNull();
});

test('the no verdict pill is neutral, never amber or red, and hatched; a judged zero is not', async () => {
  const { container } = await render(
    <VerdictBadge verdict={{ passed: null, has_verdict: false, error_type: null }} />,
  );
  const pill = container.querySelector('[data-tone]');
  expect(pill?.getAttribute('data-tone')).toBe('neutral');
  expect(pill?.textContent).toBe('no verdict');
  // The hatch lies over the pill's leading end at its full height. It brings its own gray fill, so
  // it is the one background there and no verdict color joins it.
  const hatch = pill?.parentElement?.querySelector('.bg-hatch');
  expect(hatch?.className.split(' ')).toEqual(expect.arrayContaining(['absolute', 'inset-y-0', 'start-0']));
  expect(hatch?.className).not.toMatch(/bg-(?!hatch)/);
  // The hatch is decoration: the words say it.
  expect(hatch?.getAttribute('aria-hidden')).toBe('true');
  cleanup();

  // A run judged at zero failed: red, with no hatch, so the two are told apart at a glance.
  const zero = await render(
    <VerdictBadge verdict={{ passed: false, has_verdict: true, error_type: null }} />,
  );
  expect(zero.container.querySelector('[data-tone]')?.getAttribute('data-tone')).toBe('danger');
  expect(zero.container.querySelector('.bg-hatch')).toBeNull();
});

test("a verdict's reason stays on the badge's line, cut where it does not fit and whole on hover", async () => {
  const { container } = await render(
    <VerdictBadge verdict={{ passed: null, has_verdict: false, error_type: 'patch_apply_failed' }} />,
  );
  const reason = container.querySelector('[title="patch_apply_failed"]');
  expect(reason?.textContent).toBe('patch_apply_failed');
  expect(reason?.className.split(' ')).toContain('truncate');
  // The line never wraps, and the badge is never the part that gives way.
  expect(reason?.parentElement?.className.split(' ')).toContain('whitespace-nowrap');
  expect(container.querySelector('.bg-hatch')?.parentElement?.className.split(' ')).toContain('flex-none');
});

test('a run in flight shows its lifecycle status, and one that finished unnamed shows no verdict', async () => {
  const running = await render(
    <RunVerdictBadge run={{ status: 'running', passed: null, has_verdict: null, error_type: null }} />,
  );
  expect(running.container.textContent).toBe('running');
  cleanup();

  const unnamed = await render(
    <RunVerdictBadge run={{ status: 'completed', passed: null, has_verdict: false, error_type: null }} />,
  );
  expect(unnamed.container.textContent).toBe('no verdict');
});

test('a lifecycle status is never green or red, and a run that stopped on an error reads errored', async () => {
  const { container } = await render(
    <>
      <StatusBadge status="completed" />
      <StatusBadge status="failed" />
      <StatusBadge status="cancelled" />
    </>,
  );
  const badges = [...container.querySelectorAll('[data-tone]')].map(
    (badge) => `${badge.getAttribute('data-tone')}: ${badge.textContent}`,
  );
  expect(badges).toEqual(['neutral: completed', 'neutral: errored', 'neutral: cancelled']);
});
