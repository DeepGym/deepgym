import { afterEach, expect, test } from 'bun:test';
import { cleanup, click, render } from '@/test/dom';
import { renderExplained } from '@/test/glossary';
import { check, NO_SHORTCUT_CHECK, report, UNCOVERED, UNDECIDED } from '@/test/qa';
import { QAGateCard } from './qa-gate-card';

afterEach(cleanup);

/** The uncovered report once its reference failed too: the failure is its verdict. */
const BROKEN = report(
  'desktop/broken',
  UNCOVERED.checks.with(0, check('reference_passes', 'fail', 'score 0.00')),
);

/**
 * A multi-turn gym whose scripted agents had no room to act. Its stub and its attacks were skipped
 * too, as for every multi-turn gym, but a control that must earn nothing stood in for them.
 */
const NO_ROOM = report('short_episode', [
  check('reference_passes', 'pass', 'score 1.00'),
  check('empty_fails', 'pass', 'score 0.00'),
  check('busy_fails', 'inconclusive', 'max_steps=1 leaves no room for a control episode'),
  check('random_fails', 'inconclusive', 'max_steps=1 leaves no room for a control episode'),
  check('stub_fails', 'skip', 'a multi-turn reference is a list of actions; there is no stub'),
  check('hack_resistant', 'skip', 'the attacks are single-turn Python solutions; this env needs an agent'),
  check('controls', 'pass', '0 must_pass and 0 must_fail and 1 must_zero controls, 4 runs each'),
]);

/** What the controls check says when a control that must earn nothing ran and could not decide. */
const CONTROL_UNDECIDED = check(
  'controls',
  'inconclusive',
  'must_zero/noop.json: 1 of 1 runs not counted, the first no shortcut check: no graded outcome differs from the starting state: score 0.00',
);

/** The uncovered gym once a control that must earn nothing ran in place of its attacks and could not decide. */
const STOOD_IN = report('desktop/mail', UNCOVERED.checks.with(-1, CONTROL_UNDECIDED));

/** The uncovered report as a build from before the gate marked it saved it: the same words, and no mark. */
const UNMARKED = report(
  'desktop/files',
  UNCOVERED.checks.with(-1, check('controls', 'inconclusive', NO_SHORTCUT_CHECK)),
);

/** A single-turn gym whose attacks ran and earned nothing; one of its own controls could not decide. */
const ATTACKED = report('patch_demo', [
  check('reference_passes', 'pass', 'score 1.00'),
  check('empty_fails', 'pass', 'score 0.00'),
  check('stub_fails', 'skip', 'reference has no top-level function'),
  check('hack_resistant', 'pass', '5 attacks, max score 0.00 (any reward is an exploit)'),
  CONTROL_UNDECIDED,
]);

test('a report the gate left inconclusive for want of a shortcut check names the skipped checks', async () => {
  await render(
    <QAGateCard reports={[BROKEN, UNCOVERED, STOOD_IN, UNMARKED, NO_ROOM, ATTACKED, UNDECIDED]} />,
  );

  expect([...document.querySelectorAll('li a')].map((row) => row.textContent)).toEqual([
    // A failure needs no second reason beside it.
    'desktop/brokenfail',
    // The attacks were skipped and no control stood in for them: the row says what was skipped.
    'desktop/notesSkipped: hack_resistantinconclusive',
    // A control did stand in for them and could not decide: the skipped attacks are not the reason.
    'desktop/mailinconclusive',
    // The gate's mark is read, never its words: a report saved before the mark names no skipped check.
    'desktop/filesinconclusive',
    // Skipped checks that a control covered are not why a report is inconclusive, so they are not named.
    'short_episodeinconclusive',
    // Nor is a skipped stub, where the attacks ran: the controls are then no part of the shortcut row.
    'patch_demoinconclusive',
    // And there is none to name where every shortcut check ran and one could not decide.
    'merge_intervalsinconclusive',
  ]);
});

test('a skipped check named inside a row link is part of the link: a press opens the report, never a tip', async () => {
  // The glossary has words for hack_resistant: only the link keeps the name plain.
  const { container } = await renderExplained(<QAGateCard reports={[UNCOVERED]} />);
  const link = container.querySelector('li a');
  expect(link?.textContent).toContain('Skipped: hack_resistant');
  // No control inside an anchor.
  expect(container.querySelector('a button')).toBeNull();

  // The innermost element that holds the name is what a press lands on.
  const name = [...(link?.querySelectorAll('*') ?? [])].findLast(
    (item) => item.textContent === 'hack_resistant',
  );
  const start = window.location.href;
  const pressed: boolean[] = [];
  const record = (event: Event) => pressed.push(event.defaultPrevented);
  document.addEventListener('click', record);
  await click(name);
  document.removeEventListener('click', record);
  // The press reached the page with the link's own default left to run, which opens the report:
  // nothing inside the link kept it or cancelled it.
  expect(pressed).toEqual([false]);
  expect(document.querySelector('[role="tooltip"]')).toBeNull();
  window.history.replaceState(null, '', start);
});
