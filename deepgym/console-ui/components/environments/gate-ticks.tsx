import {
  type RemixiconComponentType,
  RiCheckLine,
  RiCloseLine,
  RiQuestionLine,
  RiSubtractLine,
} from '@remixicon/react';
import { type GateGroup, gateGroups, unbackedPass } from '@/components/qa/gate';
import { QAStatusBadge } from '@/components/ui/status-badge';
import type { QAReport, QAStatus } from '@/lib/types';
import { cx } from '@/utils/cx';

/**
 * What each of the gate's three controls runs, as `deepgym qa` judges it (src/deepgym/qa/checks.py
 * and gate.py). A mark's tooltip says it after the control's name and what it must do.
 */
const CONTROL_HINT: Record<Exclude<GateGroup['key'], 'other'>, string> = {
  reference: 'The reference solution or episode, scored like any answer.',
  empty: 'An empty solution, or an agent that stops at once.',
  shortcut:
    'A stub, an agent that tries every action, a random agent and known reward hacks: any reward is an exploit. Where the reward hacks cannot run, the answers the environment ships that must earn nothing stand in for them.',
};

/** A group of a report with the status it is shown with, and why when that is not its checks' own. */
interface ShownGroup {
  group: GateGroup;
  /** Null when the report has no check behind the group: not checked, never skipped. */
  status: QAStatus | null;
  reason: string | null;
}

/**
 * A report's groups as the gate stands behind them: the worst of them is the report's
 * `gateVerdict`. The shortcut control of a pass that no shortcut check backs could not decide,
 * whatever its skipped checks say.
 */
function shownGroups(report: QAReport): ShownGroup[] {
  const unbacked = unbackedPass(report);
  return gateGroups(report).map((group) =>
    unbacked !== null && group.key === 'shortcut'
      ? { group, status: 'inconclusive', reason: unbacked }
      : { group, status: group.checks.length ? group.status : null, reason: null },
  );
}

const MARK: Record<QAStatus | 'none', { icon: RemixiconComponentType; className: string; word: string }> = {
  pass: { icon: RiCheckLine, className: 'text-verdict-pass', word: 'passed' },
  fail: { icon: RiCloseLine, className: 'text-verdict-fail', word: 'failed' },
  inconclusive: { icon: RiQuestionLine, className: 'text-verdict-partial', word: 'inconclusive' },
  skip: { icon: RiSubtractLine, className: 'text-text-tertiary', word: 'skipped' },
  none: { icon: RiSubtractLine, className: 'text-text-tertiary', word: 'not checked' },
};

/**
 * What a mark says on hover: its control as the gate rows name it, with why it could not decide
 * when its checks do not say, or which of the other checks did not pass.
 */
const markTitle = ({ group, reason }: ShownGroup, word: string): string =>
  group.key === 'other'
    ? group.checks
        .filter((check) => check.status === 'fail' || check.status === 'inconclusive')
        .map((check) => `${check.name}: ${check.status}, ${check.details}`)
        .join('\n')
    : [`${group.label} ${group.expects}: ${word}.`, reason && `${reason}.`, CONTROL_HINT[group.key]]
        .filter(Boolean)
        .join(' ');

/**
 * The gate as status marks: reference, empty and shortcut, then "other" when another check failed
 * or could not decide. `compact` draws the marks alone (each word in its tooltip and for screen
 * readers), for a table column; a skipped or missing report is one quiet word either way.
 */
export function GateTicks({ report, compact = false }: { report: QAReport | undefined; compact?: boolean }) {
  if (!report) return <span className="text-caption-1-regular text-text-tertiary">not checked</span>;
  if (report.status === 'skip') {
    return (
      <span title={`QA skipped: ${report.checks.map((check) => check.details).join('; ')}`}>
        <QAStatusBadge status="skip" />
      </span>
    );
  }
  // A failed or undecided check outside the three controls fails the gate too, so it shows.
  const marks = shownGroups(report).filter(
    ({ group, status }) => group.key !== 'other' || status === 'fail' || status === 'inconclusive',
  );
  return (
    <span className={cx('inline-flex items-center whitespace-nowrap', compact ? 'gap-1' : 'gap-2')}>
      {marks.map((shown) => {
        const mark = MARK[shown.status ?? 'none'];
        const Icon = mark.icon;
        return (
          // Relative, so the screen-reader text stays inside a scrolling table.
          <span
            key={shown.group.key}
            title={markTitle(shown, mark.word)}
            className={cx('relative inline-flex items-center gap-0.5 text-caption-1-medium', mark.className)}
          >
            <Icon aria-hidden className="size-3.5 shrink-0" />
            <span className={compact ? 'sr-only' : undefined}>{shown.group.key}</span>
            <span className="sr-only">: {mark.word}</span>
          </span>
        );
      })}
    </span>
  );
}
