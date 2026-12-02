/** A QA report as the gate's three questions, each answered by the checks `deepgym qa` ran for it. */

import type { QACheck, QAReport, QAStatus } from '@/lib/types';

export type GateKey = 'reference' | 'empty' | 'shortcut' | 'other';

export interface GateGroup {
  key: GateKey;
  label: string;
  /** What the verifier must do with the answer; null for the checks outside the three gate rows. */
  expects: string | null;
  /** The worst of its checks that ran; "skip" when none ran, which is never a pass. */
  status: QAStatus;
  /** Its checks in the report, in the report's order. */
  checks: QACheck[];
  /** How many of them ran. */
  ran: number;
}

/**
 * Which checks answer which gate row (src/deepgym/qa/checks.py and gate.py). A shortcut is an answer
 * that skips the task: a stub that returns nothing, an agent that only keeps busy or acts at random,
 * and the reward-hack attacks. Where the attacks cannot run, the environment's own controls stand
 * in for them (see `gateGroups`).
 */
const GATES: { key: Exclude<GateKey, 'other'>; label: string; expects: string; names: string[] }[] = [
  { key: 'reference', label: 'Reference solution', expects: 'must pass', names: ['reference_passes'] },
  { key: 'empty', label: 'Empty answer', expects: 'must earn nothing', names: ['empty_fails'] },
  {
    key: 'shortcut',
    label: 'Shortcut answer',
    expects: 'must earn nothing',
    names: ['stub_fails', 'busy_fails', 'random_fails', 'hack_resistant'],
  },
];

/** The environment's own controls: answers its folder ships that must pass or must earn nothing. */
const CONTROLS = 'controls';

const SEVERITY = ['fail', 'inconclusive', 'pass'] as const;

/** Combine verdicts as `deepgym qa` does: any fail fails, then any inconclusive; skips count only alone. */
const overallStatus = (statuses: QAStatus[]): QAStatus =>
  SEVERITY.find((status) => statuses.includes(status)) ?? 'skip';

const group = (key: GateKey, label: string, expects: string | null, checks: QACheck[]): GateGroup => ({
  key,
  label,
  expects,
  checks,
  status: overallStatus(checks.map((check) => check.status)),
  ran: checks.filter((check) => check.status !== 'skip').length,
});

/**
 * A report as the three gate rows, then the rest of its checks as a fourth group when it has any.
 * When the reward-hack attacks were skipped, the gate asks the controls for an answer that must
 * earn nothing, so the controls check is part of the shortcut row: with none, that row cannot pass.
 */
export function gateGroups(report: QAReport): GateGroup[] {
  const attacksSkipped = report.checks.some(
    (check) => check.name === 'hack_resistant' && check.status === 'skip',
  );
  const names = (gate: (typeof GATES)[number]) =>
    gate.key === 'shortcut' && attacksSkipped ? [...gate.names, CONTROLS] : gate.names;
  const gated = new Set(GATES.flatMap(names));
  const groups = GATES.map((gate) =>
    group(
      gate.key,
      gate.label,
      gate.expects,
      report.checks.filter((check) => names(gate).includes(check.name)),
    ),
  );
  const other = report.checks.filter((check) => !gated.has(check.name));
  return other.length ? [...groups, group('other', 'Other checks', null, other)] : groups;
}

/** Whether any check of the shortcut row ran. */
const shortcutChecked = (report: QAReport): boolean =>
  gateGroups(report).some((item) => item.key === 'shortcut' && item.ran > 0);

/**
 * The verdict a report is shown with: its own, but a pass stands only if something tried a
 * shortcut. With every check of that row skipped, nothing shows that a shortcut earns nothing, so
 * the report reads inconclusive and is never drawn as a pass.
 */
export const gateVerdict = (report: QAReport): QAStatus =>
  report.status === 'pass' && !shortcutChecked(report) ? 'inconclusive' : report.status;
