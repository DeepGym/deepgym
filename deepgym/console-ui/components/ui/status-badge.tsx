import { Badge, type BadgeTone } from '@/components/affect/badge-clean';
import { formatPercent, formatScore } from '@/lib/format';
import { errorWords, useGlossary } from '@/lib/glossary';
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
import { scoreTone, type Tone } from '@/lib/verdict';
import { cx } from '@/utils/cx';
import { ExplainedName } from './explained-name';

type Status = RunStatus | JobStatus | EpisodeStatus;

/**
 * Green and red belong to a verdict, so a lifecycle status takes neither. The API's "failed" is a
 * run that stopped on an error before anything judged it: it reads "errored", never "failed".
 */
const STATUS: Record<Status, { tone: BadgeTone; live?: boolean; label?: string }> = {
  queued: { tone: 'neutral' },
  running: { tone: 'info', live: true },
  cancelling: { tone: 'warning', live: true },
  completed: { tone: 'neutral' },
  failed: { tone: 'neutral', label: 'errored' },
  cancelled: { tone: 'neutral' },
};

/** A lifecycle status in words: the API's own, but for "failed" (see STATUS). */
export const statusLabel = (status: Status): string => STATUS[status].label ?? status;

/** Badge for a run's, job's or episode's lifecycle status, with a pulsing dot while it works. */
export function StatusBadge({ status }: { status: Status }) {
  const { tone, live } = STATUS[status];
  return (
    <Badge dot tone={tone} live={live}>
      {statusLabel(status)}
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
 * The pill of a run nothing judged: neutral, never amber or red, and hatched at its leading end, at
 * its full height, with the fill no verdict has in a bar. So it is told from a judged zero at a
 * glance, and the words stay on the plain fill, where they read.
 */
function NoVerdictBadge() {
  return (
    <span className="relative inline-flex max-w-full flex-none overflow-hidden rounded-sm align-middle">
      {/* The empty icon keeps the room in front of the words that the hatch lies over. */}
      <Badge icon={<span />}>no verdict</Badge>
      <span aria-hidden className="absolute inset-y-0 start-0 w-3.5 bg-hatch" />
    </span>
  );
}

/**
 * The most room a verdict and its reason take in a table (`DataTable`, the container named `table`).
 * A cell is as wide as its text, so without a cap a long reason takes the name's room and then
 * pushes the table out of its card. The cap is the table's width less what the rest of a row
 * keeps: its name, its other cells and the verdict cell's insets. The numbers here suit a table
 * like Runs. A table whose rows keep more or less sets its own on its verdict column, with
 * `--verdict-rest`: Episodes and the eval list on a run's page do.
 */
const TABLE_CAP = cx(
  // Narrower than 40rem such a table keeps its name and its verdict, and the rest of a row is
  // 13.5rem (216px): a name of 188px and the insets, 28px. Never less than 4.875rem (78px), for
  // the widest badge, "no verdict", 77.1px: the reason is the part that gives way, not the verdict.
  '@max-[40rem]/table:max-w-[max(4.875rem,100cqw-var(--verdict-rest,13.5rem))]',
  // From 40rem the other columns are back and the rest is 27.5rem (440px): in Runs the score
  // (116px), the date (about 80px, as wide as its text) and the insets (24px), which leaves the
  // name about 220px. The two never take more than 35% of the table.
  '@min-[40rem]/table:max-w-[min(100cqw-var(--verdict-rest,27.5rem),35cqw)]',
);

/**
 * Pass/fail badge, or a neutral, hatched "no verdict" when the verifier or sandbox failed instead of
 * judging, so that 0 is never shown as a fail; the error type follows whenever there is one, as the
 * reason, with what it means for a run with this verdict or without one in its tooltip. Both stay
 * on one line, so a table row keeps its height: where the reason does not fit it is cut with an
 * ellipsis, never broken inside a word, and its tooltip shows the whole of it. A run that did not
 * pass reads "partial", in amber, where the page counts it apart from the failures and says so with
 * `partial`. In a table the two have a cap (`TABLE_CAP`). Inside a link the reason is its name alone.
 */
export function VerdictBadge({
  verdict,
  partial = false,
  inLink = false,
}: {
  verdict: Pick<EpisodeSummary, 'passed' | 'has_verdict' | 'error_type'>;
  partial?: boolean;
  inLink?: boolean;
}) {
  const glossary = useGlossary();
  const badge =
    verdict.has_verdict === false ? (
      <NoVerdictBadge />
    ) : partial && verdict.passed === false ? (
      <Badge tone="warning">partial</Badge>
    ) : (
      <PassBadge passed={verdict.passed} />
    );
  if (!verdict.error_type) return badge;
  return (
    <span className={cx('inline-flex max-w-full min-w-0 items-center gap-1.5 whitespace-nowrap', TABLE_CAP)}>
      {badge}
      <ExplainedName
        name={verdict.error_type}
        words={inLink ? undefined : errorWords(glossary, verdict.error_type, verdict.has_verdict)}
        cut
        className="text-caption-1-medium text-text-secondary"
      />
    </span>
  );
}

/**
 * A run's or a job episode's verdict once it has finished, with one or without; its lifecycle
 * status before that.
 */
export function RunVerdictBadge({
  run,
  partial,
  inLink,
}: {
  run: Pick<RunSummary, 'passed' | 'has_verdict' | 'error_type'> & { status: Status };
  /** See `VerdictBadge`. */
  partial?: boolean;
  /** See `VerdictBadge`. */
  inLink?: boolean;
}) {
  if (run.has_verdict === null) return <StatusBadge status={run.status} />;
  return <VerdictBadge verdict={run} partial={partial} inLink={inLink} />;
}

interface JudgedScoreProps {
  run: Pick<RunSummary, 'has_verdict' | 'score'>;
  /** Type size only. */
  className?: string;
}

/**
 * The score of a run that was judged, to follow its badge as in "pass 1.00". A run nothing judged
 * has none to show: its 0 means nothing.
 */
export function JudgedScore({ run, className }: JudgedScoreProps) {
  if (!run.has_verdict || run.score === null) return null;
  return (
    <span className={cx('flex-none text-text-secondary tabular-nums', className)}>
      {formatScore(run.score)}
    </span>
  );
}

/**
 * How many runs nothing judged, as a table's figure: in the neutral tone of no verdict, never a
 * failure's red, and quiet when there is none. `rate` adds the share of the runs they are.
 */
export function NoVerdictCount({ count, rate }: { count: number; rate?: number | null }) {
  if (!count) return <span className="text-text-tertiary">0</span>;
  return (
    <span className="text-verdict-none">
      {count}
      {rate != null && <span className="text-caption-1-medium"> ({formatPercent(rate)})</span>}
    </span>
  );
}

const QA: Record<QAStatus, { tone: BadgeTone; label: string }> = {
  pass: { tone: 'success', label: 'pass' },
  fail: { tone: 'danger', label: 'fail' },
  inconclusive: { tone: 'warning', label: 'inconclusive' },
  skip: { tone: 'neutral', label: 'skipped' },
};

/** Badge for a QA report's or check's verdict, in the words `deepgym qa` prints. */
export function QAStatusBadge({ status }: { status: QAStatus }) {
  return <Badge tone={QA[status].tone}>{QA[status].label}</Badge>;
}

/** Where an environment's QA badge would stand when no report names it: one quiet word, not a verdict. */
export function QANotChecked() {
  return <span className="text-caption-1-regular text-text-tertiary">not checked</span>;
}

const SCORE_TONE: Record<Tone, BadgeTone> = { good: 'success', warn: 'warning', bad: 'danger' };

/**
 * A judged score in [0, 1] as a badge coloured by its band (green from 0.8, amber from 0.5, red
 * below). Not for a step reward: most steps of a passing episode earn 0, so that is a plain number.
 */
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
