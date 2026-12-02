import { Badge, type BadgeTone } from '@/components/affect/badge-clean';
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

type Status = RunStatus | JobStatus | EpisodeStatus;

const STATUS: Record<Status, { tone: BadgeTone; live?: boolean }> = {
  queued: { tone: 'neutral' },
  running: { tone: 'info', live: true },
  cancelling: { tone: 'warning', live: true },
  completed: { tone: 'success' },
  failed: { tone: 'danger' },
  cancelled: { tone: 'neutral' },
};

/** Badge for a run's, job's or episode's lifecycle status, with a pulsing dot while it works. */
export function StatusBadge({ status }: { status: Status }) {
  return (
    <Badge dot {...STATUS[status]}>
      {status}
    </Badge>
  );
}

const TRACE_STATUS: Record<TraceStatus, BadgeTone> = { complete: 'neutral', incomplete: 'warning' };

/** Badge for whether a trace's episode was scored ("complete") or not yet, or never ("incomplete"). */
export function TraceStatusBadge({ status }: { status: TraceStatus }) {
  return <Badge tone={TRACE_STATUS[status]}>{status}</Badge>;
}

/** Pass/fail badge; a dash while unknown. */
export function PassBadge({ passed }: { passed: boolean | null }) {
  if (passed === null) return <span className="text-text-tertiary">-</span>;
  return <Badge tone={passed ? 'success' : 'danger'}>{passed ? 'pass' : 'fail'}</Badge>;
}

/**
 * Pass/fail badge, or a gray "no verdict" when the verifier or sandbox failed instead of judging, so
 * that 0 is never shown as a fail; the error type follows whenever there is one, as the reason.
 * Both stay on one line, so a table row keeps its height: where the reason does not fit it is cut
 * with an ellipsis, never broken inside a word, and hovering it shows the whole of it.
 */
export function VerdictBadge({
  verdict,
}: {
  verdict: Pick<EpisodeSummary, 'passed' | 'has_verdict' | 'error_type'>;
}) {
  const badge =
    verdict.has_verdict === false ? <Badge>no verdict</Badge> : <PassBadge passed={verdict.passed} />;
  if (!verdict.error_type) return badge;
  return (
    <span className="inline-flex max-w-full min-w-0 items-center gap-1.5 whitespace-nowrap">
      {badge}
      <span
        className="min-w-0 truncate font-mono text-caption-1-medium text-text-secondary"
        title={verdict.error_type}
      >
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

const QA_TONE: Record<QAStatus, BadgeTone> = {
  pass: 'success',
  fail: 'danger',
  inconclusive: 'warning',
  skip: 'neutral',
};

/** Badge for a QA report's or check's verdict. */
export function QAStatusBadge({ status }: { status: QAStatus }) {
  return <Badge tone={QA_TONE[status]}>{status}</Badge>;
}

const SCORE_TONE: Record<Tone, BadgeTone> = { good: 'success', warn: 'warning', bad: 'danger' };

/** A score in [0, 1] as a badge coloured by its band (green from 0.8, amber from 0.5, red below). */
export function ScoreChip({ score }: { score: number }) {
  return <Badge tone={SCORE_TONE[scoreTone(score)]}>{formatScore(score)}</Badge>;
}

const KIND_TONE: Record<EnvKind, BadgeTone> = {
  'single-turn': 'neutral',
  'multi-turn': 'info',
  'computer-use': 'purple',
};

/** Badge for an environment's interaction kind. */
export function KindBadge({ kind }: { kind: EnvKind }) {
  return <Badge tone={KIND_TONE[kind]}>{kind}</Badge>;
}
