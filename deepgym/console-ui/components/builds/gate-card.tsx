import { gateVerdict } from '@/components/qa/gate';
import { GateRows } from '@/components/qa/gate-rows';
import { Headline } from '@/components/qa/report-line';
import { Card } from '@/components/ui/card';
import { CopyButton } from '@/components/ui/copy-button';
import { EmptyState } from '@/components/ui/empty-state';
import { QAStatusBadge } from '@/components/ui/status-badge';
import { cx } from '@/utils/cx';
import { isBuilding, qaReport } from './build';
import { ShortId } from './short-id';
import { QUIET_TEXT } from './text-tone';
import { TimeAgo } from './time-ago';
import type { BuildDetail, BuildGate } from './types';

/** Where and when the gate ran, and the hash of the gym it checked. */
function RanOn({ gate }: { gate: BuildGate }) {
  const hash = gate.environment_sha256;
  return (
    <p
      className={cx(
        QUIET_TEXT,
        'flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-separator-border px-4 py-3',
      )}
    >
      <span>
        Ran on <span className="font-mono text-text-secondary">{gate.mode}</span>
      </span>
      <span>
        Checked <TimeAgo at={gate.checked_at} className="text-text-secondary" />
      </span>
      {hash ? (
        <span className="flex items-center gap-1">
          Gym hash
          <ShortId value={hash} className="text-text-secondary" />
          <CopyButton text={hash} label="Copy gym hash" />
        </span>
      ) : (
        <span>Gym hash not recorded</span>
      )}
    </p>
  );
}

/** Why the card has no report to show, in one line. */
function noReport(build: BuildDetail): string {
  // A build makes the copy of the gym it checks right before its gate starts.
  if (build.status === 'running' && build.gym_path) return 'The gate is checking the gym';
  if (isBuilding(build)) return 'No gate report yet';
  return ['agent_crashed', 'agent_stopped', 'gate_not_run'].includes(build.status)
    ? 'The gate did not run'
    : 'No gate report';
}

/**
 * The QA gate of one build, read as the QA pages read a report: its verdict, how its checks ended,
 * the reference, empty and shortcut rows with any other checks, then where and when it ran. One
 * line while there is no report.
 */
export function GateCard({ build }: { build: BuildDetail }) {
  const { gate } = build;
  if (!gate) {
    return (
      <Card title="QA gate">
        <EmptyState title={noReport(build)} />
      </Card>
    );
  }
  const report = qaReport(gate, build.gym);
  return (
    <Card title="QA gate" actions={<QAStatusBadge status={gateVerdict(report)} />} flush>
      <div className="flex flex-col gap-2 px-4 pb-3">
        <p className="text-body-2-regular break-words text-text-primary">
          <Headline report={report} />
        </p>
        {/* The build command says so after every pass: the gate is not the review. */}
        {gate.status === 'pass' && (
          <p className="text-caption-1-regular text-text-secondary">
            A passing gate means the automated checks passed. Read{' '}
            <code className="font-mono">verifier.py</code>, and the reasons in any{' '}
            <code className="font-mono">equivalent_mutants.json</code>, before approving the gym with{' '}
            <code className="font-mono whitespace-nowrap">deepgym qa --approve</code>.
          </p>
        )}
      </div>
      <GateRows report={report} />
      <RanOn gate={gate} />
    </Card>
  );
}
