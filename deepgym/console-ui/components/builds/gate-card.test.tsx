import { afterEach, expect, spyOn, test } from 'bun:test';
import { cleanup, click, render } from '@/test/dom';
import { undecided } from '@/test/qa';
import { CRASHED, FAILED, INCONCLUSIVE, PASSED, RUNNING, UNCOVERED, UNRECORDED } from './fixtures';
import { GateCard } from './gate-card';
import { check } from './samples/gate';
import { page } from './test-kit';
import type { BuildDetail, BuildGate } from './types';

afterEach(cleanup);

/** The gate report of a sample build that has one. */
function report(build: BuildDetail): BuildGate {
  if (!build.gate) throw new Error(`build ${build.id} has no gate report`);
  return build.gate;
}

/** The checks of a gym whose verifier raised before it opened the answer. */
const { checks: RAISED } = undecided('verifier-raises');

/** Each gate row as it reads: its label and what it expects, its verdict, then its details. */
const rows = () => [...document.querySelectorAll('li')].map((row) => row.textContent);

/** The row whose label starts with `label`. */
const row = (label: string) => rows().find((text) => text?.startsWith(label));

/** The names of the checks a row shows, in mono as a check's name always is. */
const named = (label: string) =>
  [...document.querySelectorAll('li')]
    .find((item) => item.textContent?.startsWith(label))
    ?.querySelectorAll('.font-mono')
    .values()
    .map((name) => name.textContent)
    .toArray();

test('a report reads as the QA pages read one: the verdict, how its checks ended, then the gate rows', async () => {
  await render(<GateCard build={FAILED} />);

  expect(page()).toStartWith('QA gatefailQA failed: 5 of 6 checks passed, 1 failed');
  // Each row's label with what it expects, then its verdict.
  const heads = [...document.querySelectorAll('li > div:first-child')].map((head) =>
    [...head.children].map((part) => part.textContent),
  );
  expect(heads).toEqual([
    ['Reference solution must pass', 'pass'],
    ['Empty answer must earn nothing', 'pass'],
    ['Shortcut answer must earn nothing', 'pass'],
    ['Other checks', 'fail'],
  ]);
  // The row says the line of the check that decided it, whole.
  expect(row('Other checks')).toContain(`controls ${report(FAILED).checks.at(-1)?.details}`);
});

test('the controls answer for a shortcut only when the attacks were skipped; otherwise they are another check', async () => {
  const { rerender } = await render(<GateCard build={FAILED} />);
  expect(named('Other checks')).toEqual(['controls']);

  await rerender(<GateCard build={UNCOVERED} />);
  // The row says the first check that decided it, then the skipped attacks by name.
  expect(named('Shortcut answer')).toEqual(['busy_fails', 'stub_fails', 'hack_resistant']);
  expect(named('Other checks')).toEqual(['wrong_artifact_coverage']);
});

test('a check shows the score the gate sent with it, and none where it sent none', async () => {
  const { rerender } = await render(<GateCard build={PASSED} />);
  expect(row('Reference solution')).toEndWith('score 1.00 (40/40 cases passed)Score 1.00');

  await rerender(<GateCard build={INCONCLUSIVE} />);
  expect(row('Reference solution')).not.toContain('Score');
});

test('a pass that no shortcut check backs reads inconclusive, as on the QA pages', async () => {
  const gate = report(PASSED);
  const checks = [
    check('reference_passes', 'pass', 'score 1.00', 1),
    check('hack_resistant', 'skip', 'skipped'),
  ];
  await render(<GateCard build={{ ...PASSED, gate: { ...gate, checks } }} />);

  expect(page()).toStartWith('QA gateinconclusiveQA inconclusive: no shortcut check ran');
});

test('a gate that could not decide gives the first reason, in two lines at most', async () => {
  await render(<GateCard build={{ ...INCONCLUSIVE, gate: { ...report(INCONCLUSIVE), checks: RAISED } }} />);

  expect(document.querySelector('p .line-clamp-2')?.textContent).toBe(
    "QA inconclusive, see reference_passes: The verifier's own code raised an error, so it judged nothing (0 of 7 checks passed, 7 inconclusive)",
  );
});

test('a passing gate says it is not the review; a gate that did not pass has nothing to approve', async () => {
  const note =
    'A passing gate means the automated checks passed. Read verifier.py, and the reasons in any equivalent_mutants.json, before approving the gym with deepgym qa --approve.';
  const { rerender } = await render(<GateCard build={PASSED} />);
  expect(page()).toContain(note);
  // The command to type is never broken at its "-" over two lines.
  const command = [...document.querySelectorAll('code')].find(
    (code) => code.textContent === 'deepgym qa --approve',
  );
  expect(command?.className).toContain('whitespace-nowrap');

  await rerender(<GateCard build={FAILED} />);
  expect(page()).not.toContain('before approving');

  await rerender(<GateCard build={UNCOVERED} />);
  expect(page()).toStartWith('QA gateinconclusive');
  expect(page()).not.toContain(note);
});

test('without a report the card is one line: why there is none, and never the crash reason again', async () => {
  const { rerender } = await render(<GateCard build={RUNNING} />);
  expect(page()).toBe('QA gateNo gate report yet');

  // The agent has exited and the build has its copy of the gym: what still runs is the gate.
  const checking = { ...PASSED, status: 'running', finished_at: null, exit_code: null, gate: null };
  await rerender(<GateCard build={checking} />);
  expect(page()).toBe('QA gateThe gate is checking the gym');

  await rerender(<GateCard build={CRASHED} />);
  expect(page()).toBe('QA gateThe gate did not run');

  // An error after the agent left its gym, before the gate reported: the page says why up top.
  const stopped = { ...PASSED, status: 'gate_not_run', gate: null, error: 'Docker is not running' };
  await rerender(<GateCard build={stopped} />);
  expect(page()).toBe('QA gateThe gate did not run');

  await rerender(<GateCard build={{ ...UNRECORDED, gate: null }} />);
  expect(page()).toBe('QA gateNo gate report');
});

test('the meta line says where and when the gate ran, and copies the whole gym hash', async () => {
  const copied: string[] = [];
  spyOn(navigator.clipboard, 'writeText').mockImplementation(async (text: string) => {
    copied.push(text);
  });
  const { rerender } = await render(<GateCard build={PASSED} />);
  const gate = report(PASSED);
  const hash = gate.environment_sha256 ?? '';

  expect(page()).toContain('Ran on docker');
  expect(document.querySelector('time')?.getAttribute('title')).toBe(gate.checked_at);
  const prefix = document.querySelector(`[title="${hash}"]`)?.textContent ?? '';
  expect(prefix.length).toBeGreaterThan(0);
  expect(prefix.length).toBeLessThan(hash.length);
  expect(hash.startsWith(prefix)).toBe(true);
  await click(document.querySelector('button[aria-label="Copy gym hash"]'));
  expect(copied).toEqual([hash]);

  await rerender(<GateCard build={INCONCLUSIVE} />);
  expect(page()).toContain('Ran on local');
  expect(page()).toContain('hash not recorded');
  expect(document.querySelector('button[aria-label="Copy gym hash"]')).toBeNull();

  // A key the report left out reads as one sent as null.
  const { environment_sha256: _hash, ...rest } = gate;
  await rerender(<GateCard build={{ ...PASSED, gate: rest }} />);
  expect(page()).toContain('Gym hash not recorded');
  expect(page()).not.toContain('undefined');
});
