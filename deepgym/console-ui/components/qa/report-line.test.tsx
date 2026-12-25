import { afterEach, expect, test } from 'bun:test';
import { cleanup } from '@/test/dom';
import { GLOSSARY, renderExplained, tipOnFocus } from '@/test/glossary';
import { PASSING, UNPROBED, undecided } from '@/test/qa';
import { gateReason } from './gate';
import { Headline, ReasonLine } from './report-line';

afterEach(cleanup);

test('the check a line names explains itself, with one tooltip', async () => {
  for (const Line of [ReasonLine, Headline]) {
    const { container } = await renderExplained(<Line report={undecided('verifier-raises')} />);

    expect(await tipOnFocus('reference_passes')).toBe(
      `reference_passes: ${GLOSSARY.checks.reference_passes}`,
    );
    // The line's own title stays shut over the name.
    expect(container.querySelector('button')?.getAttribute('title')).toBe('');
    cleanup();
  }
});

test('the headline names the check before the reason, where no width cuts it', async () => {
  const { container } = await renderExplained(<Headline report={undecided('harbor')} />);

  expect(container.textContent).toBe(
    'QA inconclusive, see reference_passes: A Harbor task needs --mode e2b: local mode has no sandbox (0 of 8 checks passed, 5 inconclusive, 3 skipped)',
  );
  cleanup();

  // Checks that all decided leave none to name.
  const passed = await renderExplained(<Headline report={PASSING} />);
  expect(passed.container.textContent).toBe('QA passed: 5 of 5 checks passed');
});

test('a row says the same as its tooltip, and unwraps for the keyboard, which may stop past its cut', async () => {
  const { container } = await renderExplained(<ReasonLine report={undecided('harbor')} />);

  const line = container.querySelector('span');
  expect(line?.textContent).toBe(gateReason(undecided('harbor')));
  expect(line?.getAttribute('title')).toBe(gateReason(undecided('harbor')));
  expect(line?.className.split(' ')).toContain('has-focus-visible:whitespace-normal');
});

test('a row whose report no shortcut check backs names the skipped ones, each explained', async () => {
  const { container } = await renderExplained(<ReasonLine report={UNPROBED} />);

  expect(container.textContent).toBe('Skipped: stub_fails, hack_resistant');
  expect(await tipOnFocus('stub_fails')).toBe(`stub_fails: ${GLOSSARY.checks.stub_fails}`);
});
