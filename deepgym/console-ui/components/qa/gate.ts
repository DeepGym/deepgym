/** A QA report as the gate's three questions, each answered by the checks `deepgym qa` ran for it. */

import { formatCount, plural, tally } from '@/lib/format';
import type { QACheck, QAReport, QAStatus } from '@/lib/types';

type GateKey = 'reference' | 'empty' | 'shortcut' | 'other';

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
export const overallStatus = (statuses: QAStatus[]): QAStatus =>
  SEVERITY.find((status) => statuses.includes(status)) ?? 'skip';

const gateGroup = (key: GateKey, label: string, expects: string | null, checks: QACheck[]): GateGroup => ({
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
    gateGroup(
      gate.key,
      gate.label,
      gate.expects,
      report.checks.filter((check) => names(gate).includes(check.name)),
    ),
  );
  const other = report.checks.filter((check) => !gated.has(check.name));
  return other.length ? [...groups, gateGroup('other', 'Other checks', null, other)] : groups;
}

/**
 * The check that set the group's status: the first one with it, so a row's details, score and
 * trace all come from one check. Null when the report has no check for the group.
 */
export const decidingCheck = (group: GateGroup): QACheck | null =>
  group.checks.find((check) => check.status === group.status) ?? null;

/** Whether any check of the shortcut row ran. */
const shortcutChecked = (report: QAReport): boolean =>
  gateGroups(report).some((group) => group.key === 'shortcut' && group.ran > 0);

/**
 * The verdict a report is shown with: its own, but a pass stands only if something tried a
 * shortcut. With every check of that row skipped, nothing shows that a shortcut earns nothing, so
 * the report reads inconclusive and is never drawn as a pass.
 */
export const gateVerdict = (report: QAReport): QAStatus =>
  report.status === 'pass' && !shortcutChecked(report) ? 'inconclusive' : report.status;

/** The names of the report's shortcut checks that were skipped, in its order. */
export const skippedShortcutChecks = (report: QAReport): string[] =>
  gateGroups(report).flatMap((group) =>
    group.key === 'shortcut'
      ? group.checks.filter((check) => check.status === 'skip').map((check) => check.name)
      : [],
  );

/** What stands before the names of skipped checks, in a sentence and where a part draws the names. */
export const SKIPPED = 'Skipped:';

/**
 * Whether `deepgym qa` itself left the report inconclusive for want of a shortcut check: the
 * attacks were skipped and no control that must earn nothing ran in their place, which the gate
 * marks on the controls check. A control that ran and could not decide is not that, and neither
 * is a report that failed: its verdict is the failure.
 */
const uncovered = (report: QAReport): boolean =>
  report.status === 'inconclusive' && report.checks.some((check) => check.no_shortcut_control);

/**
 * Why a report reads inconclusive for want of a shortcut check, as a row says it beside the
 * verdict: the names of its shortcut checks that were skipped, or that it has none, as a report
 * from before the gate ran such checks. Two kinds of report read so: one stored as a pass that no
 * shortcut check backs (`gateVerdict`), and one the gate itself withheld the pass from
 * (`uncovered`). Null for any other report. The report's headline states the same fact in its own
 * sentence (`gateHeadline`).
 */
export function shortcutGapReason(report: QAReport): string | null {
  if (gateVerdict(report) === report.status && !uncovered(report)) return null;
  const names = skippedShortcutChecks(report).join(', ');
  return names ? `${SKIPPED} ${names}` : 'No shortcut check ran';
}

const NOT_PASSED = { fail: 'failed', inconclusive: 'inconclusive', skip: 'skipped' } as const;
const VERDICT = { pass: 'passed', ...NOT_PASSED } as const;

/**
 * How the report's checks ended: how many of them passed, then the rest by name, so a check that
 * was skipped or could not decide is never read as a pass. "3 of 5 checks passed, 2 skipped".
 */
function checkCounts(report: QAReport): string {
  const passed = report.checks.filter((check) => check.status === 'pass').length;
  const rest = tally(
    report.checks.flatMap((check) => (check.status === 'pass' ? [] : [check.status])),
    NOT_PASSED,
  );
  return `${formatCount(passed)} of ${plural(report.checks.length, 'check')} passed${rest && `, ${rest}`}`;
}

const NO_CHECK_RAN = 'no check ran';

/**
 * Why a report has the verdict it is shown with, in one line: how its checks ended, what the gate
 * is missing, or, for an environment no check ran for, the reason the gate wrote on its checks.
 */
export function gateReason(report: QAReport): string {
  if (report.status === 'skip') {
    const reasons = report.checks.map((check) => check.details).filter(Boolean);
    return reasons.join('; ') || NO_CHECK_RAN;
  }
  if (gateVerdict(report) !== report.status) return `no shortcut check ran (${checkCounts(report)})`;
  // With the attacks skipped and no control that must earn nothing, the controls check says so. Its
  // details are the reason only while no other check is undecided too, as when nothing could run.
  const [undecided, ...others] = report.checks.filter((check) => check.status === 'inconclusive');
  const controls = undecided?.name === CONTROLS && others.length === 0 ? undecided : null;
  if (report.status === 'inconclusive' && controls?.details) return controls.details;
  return checkCounts(report);
}

/**
 * The verdict a report is shown with and its reason, in one line. A page that opens with this line
 * lists every check under it, so for an environment no check ran for it says only that.
 */
export function gateHeadline(report: QAReport): string {
  if (report.status === 'skip') return `QA skipped: ${NO_CHECK_RAN}`;
  return `QA ${VERDICT[gateVerdict(report)]}: ${gateReason(report)}`;
}

const ATTENTION: Record<QAStatus, number> = { fail: 0, inconclusive: 1, pass: 2, skip: 3 };

/**
 * Where a report sorts among others, by the verdict it is shown with: the ones that need a look
 * first, so failed, inconclusive, then passed. A report no check ran for has no verdict to rank, so
 * it comes last. A number, so a table can sort a column of reports by it.
 */
export const gateRank = (report: QAReport): number => ATTENTION[gateVerdict(report)];

/** Reports by `gateRank`; the order they came in is kept within a rank. */
export const byAttention = (reports: QAReport[]): QAReport[] =>
  reports.toSorted((a, b) => gateRank(a) - gateRank(b));

/** The page of an environment's QA report. */
export const reportHref = (environment: string): string =>
  `/qa/detail/?env=${encodeURIComponent(environment)}`;
