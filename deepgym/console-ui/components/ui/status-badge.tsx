import { Chip, type ChipProps } from '@/components/base/badges/chip';
import { formatScore } from '@/lib/format';
import type {
  EnvKind,
  EpisodeStatus,
  EpisodeSummary,
  JobStatus,
  QAStatus,
  RunStatus,
  RunSummary,
  TraceStatus,
} from '@/lib/types';
import { runVerdict, scoreTone, type Tone } from '@/lib/verdict';
import { cx } from '@/utils/cx';

type ChipColor = NonNullable<ChipProps['color']>;

type Status = RunStatus | JobStatus | EpisodeStatus;

const STATUS: Record<Status, { color: ChipColor; dot: string; pulse?: boolean }> = {
  queued: { color: 'neutral', dot: 'bg-foreground-icon-secondary' },
  running: { color: 'blue', dot: 'bg-accent-400', pulse: true },
  cancelling: { color: 'yellow', dot: 'bg-status-yellow-text', pulse: true },
  completed: { color: 'lime', dot: 'bg-status-lime-text' },
  failed: { color: 'rose', dot: 'bg-status-rose-text' },
  cancelled: { color: 'neutral', dot: 'bg-foreground-icon-secondary' },
};

/** Pill for a run's, job's or episode's lifecycle status, with a pulsing dot while it works. */
export function StatusBadge({ status }: { status: Status }) {
  const { color, dot, pulse } = STATUS[status];
  return (
    <Chip variant="caption" color={color} className="gap-1.5">
      <span aria-hidden className={cx('size-1.5 rounded-full', dot, pulse && 'animate-pulse')} />
      {status}
    </Chip>
  );
}

const TRACE_STATUS: Record<TraceStatus, ChipColor> = { complete: 'neutral', incomplete: 'orange' };

/** Pill for whether a trace's episode was scored ("complete") or not yet, or never ("incomplete"). */
export function TraceStatusBadge({ status }: { status: TraceStatus }) {
  return (
    <Chip variant="caption" color={TRACE_STATUS[status]}>
      {status}
    </Chip>
  );
}

/** Pass/fail pill; a dash while unknown. */
export function PassBadge({ passed }: { passed: boolean | null }) {
  if (passed === null) return <span className="text-text-tertiary">-</span>;
  return (
    <Chip variant="caption" color={passed ? 'lime' : 'rose'}>
      {passed ? 'pass' : 'fail'}
    </Chip>
  );
}

/**
 * Pass/fail pill, or "no verdict" when the verifier or sandbox failed instead of judging, so that
 * 0 is never shown as a fail; the error type follows whenever there is one, as the reason.
 */
export function VerdictBadge({
  verdict,
}: {
  verdict: Pick<EpisodeSummary, 'passed' | 'has_verdict' | 'error_type'>;
}) {
  const chip =
    verdict.has_verdict === false ? (
      <Chip variant="caption" color="yellow">
        no verdict
      </Chip>
    ) : (
      <PassBadge passed={verdict.passed} />
    );
  if (!verdict.error_type) return chip;
  return (
    <span className="inline-flex flex-wrap items-center gap-x-1.5 gap-y-0.5">
      {chip}
      <span className="font-mono text-caption-1-medium break-all text-text-error-primary">
        {verdict.error_type}
      </span>
    </span>
  );
}

/** A run's verdict once it has one (or finished without one); its lifecycle status before that. */
export function RunVerdictBadge({ run }: { run: Pick<RunSummary, 'status' | 'passed' | 'error_type'> }) {
  const verdict = runVerdict(run);
  if (verdict.has_verdict === null) return <StatusBadge status={run.status} />;
  return <VerdictBadge verdict={verdict} />;
}

const QA_COLOR: Record<QAStatus, ChipColor> = {
  pass: 'lime',
  fail: 'rose',
  inconclusive: 'yellow',
  skip: 'neutral',
};

/** Chip for a QA report's or check's verdict. */
export function QAStatusBadge({ status }: { status: QAStatus }) {
  return (
    <Chip variant="caption" color={QA_COLOR[status]}>
      {status}
    </Chip>
  );
}

const TONE_COLOR: Record<Tone, ChipColor> = { good: 'lime', warn: 'yellow', bad: 'rose' };

/** A score in [0, 1] as a pill coloured by its band (green from 0.8, amber from 0.5, red below). */
export function ScoreChip({ score }: { score: number }) {
  return (
    <Chip variant="caption" color={TONE_COLOR[scoreTone(score)]} className="font-mono tabular-nums">
      {formatScore(score)}
    </Chip>
  );
}

const KIND_COLOR: Record<EnvKind, ChipColor> = {
  'single-turn': 'neutral',
  'multi-turn': 'cyan',
  'computer-use': 'blue',
};

/** Chip for an environment's interaction kind. */
export function KindBadge({ kind }: { kind: EnvKind }) {
  return (
    <Chip variant="caption" color={KIND_COLOR[kind]}>
      {kind}
    </Chip>
  );
}
