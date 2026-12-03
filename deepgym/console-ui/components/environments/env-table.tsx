'use client';

import type { ColumnDef } from '@tanstack/react-table';
import type { ReactNode } from 'react';
import { Button } from '@/components/affect/button-clean';
import { gateRank } from '@/components/qa/gate';
import { ColumnHead } from '@/components/ui/column-head';
import { Dash } from '@/components/ui/dash';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { TableLoadError } from '@/components/ui/not-loaded';
import { ScoreChip, VerdictBadge } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { plural, timeAgo } from '@/lib/format';
import type { EnvironmentSummary, QAReport } from '@/lib/types';
import { cx } from '@/utils/cx';
import { type Attempt, agentRuns, isControl, lastJudged, sampleTrace, solverLabel } from './evidence';
import { GateTicks } from './gate-ticks';

/** A catalog row: an environment with its QA report and attempts, each undefined until loaded. */
export type EnvRow = EnvironmentSummary & {
  /** Null when it has no QA report. */
  qa: QAReport | null | undefined;
  attempts: Attempt[] | undefined;
};

/** Part of a cell that leaves a table short of room, with the columns marked `hideBelow: '40rem'`. */
const WIDE_ONLY = '@max-[40rem]:hidden';
/** What stands in for such a part once it has left. */
const NARROW_ONLY = 'hidden @max-[40rem]:inline';

const caption = (text: ReactNode, className?: string) => (
  <span className={cx('text-caption-1-regular text-text-tertiary', className)}>{text}</span>
);

/** A link to the sample trace, when there is one, named a control trace when it is one; the row itself opens the environment. */
function SampleLink({ attempts, first }: { attempts: Attempt[]; first?: boolean }) {
  const sample = sampleTrace(attempts);
  if (!sample) return null;
  return (
    <>
      {!first && ' · '}
      {/* Clicks and Enter stay on the link, so they never also open the row's environment. */}
      <TextLink
        href={sample.href}
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => event.stopPropagation()}
      >
        {isControl(sample) ? 'QA control trace' : 'sample trace'}
      </TextLink>
    </>
  );
}

/**
 * The newest judged agent run's score and who made it, then when, and the sample trace; never a 0
 * for runs without a verdict. QA controls are in the QA gate column, so they never count here. A
 * table short of room keeps the score, or the verdict without its reason, and nothing else.
 */
function LastRun({ attempts }: { attempts: Attempt[] }) {
  const runs = agentRuns(attempts);
  const last = lastJudged(attempts);
  if (!runs.length) {
    return (
      <span className="flex flex-col items-start whitespace-nowrap">
        {caption('not yet run')}
        {caption(<SampleLink attempts={attempts} first />, WIDE_ONLY)}
      </span>
    );
  }
  const [newest] = runs;
  // Two lines, like the name beside it: the verdict and who, then when and the sample trace.
  return (
    <span className="flex flex-col items-start whitespace-nowrap">
      <span className="flex items-center gap-1.5">
        {last?.score != null ? (
          <ScoreChip score={last.score} />
        ) : (
          <>
            <span className={WIDE_ONLY}>
              <VerdictBadge verdict={newest} />
            </span>
            <span className={NARROW_ONLY}>
              <VerdictBadge verdict={{ ...newest, error_type: null }} />
            </span>
          </>
        )}
        {last && caption(solverLabel(last.solver), WIDE_ONLY)}
      </span>
      {caption(
        <>
          {last ? timeAgo(last.started_at) : `${plural(runs.length, 'run')}, none judged`}
          <SampleLink attempts={attempts} />
        </>,
        WIDE_ONLY,
      )}
    </span>
  );
}

/** The id, then the kind and family where they add something, in one quiet line. */
const facts = (env: EnvironmentSummary) =>
  [env.kind, env.family && env.family !== env.kind ? env.family : ''].filter(Boolean).join(' · ');

/** One list at every width: a table short of room drops the tasks and the level, never the QA gate. */
const columns: ColumnDef<EnvRow>[] = [
  {
    id: 'name',
    accessorKey: 'name',
    header: 'Environment',
    cell: ({ row }) => (
      // The name, then the id and facts on a quiet second line. Each takes the room the column
      // has and ends in an ellipsis past it, with the whole value in its title.
      <span className="flex flex-col">
        <span title={row.original.name} className="truncate text-body-2-medium text-text-primary">
          {row.original.name}
        </span>
        <span
          title={`${row.original.id} · ${facts(row.original)}`}
          className="truncate text-caption-1-regular text-text-tertiary"
        >
          <span className="font-mono">{row.original.id}</span> · {facts(row.original)}
        </span>
      </span>
    ),
    meta: { className: NAME_CELL },
  },
  {
    id: 'tasks',
    accessorKey: 'variants',
    header: 'Tasks',
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'level',
    accessorKey: 'difficulty',
    header: 'Level',
    meta: { className: 'whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'qa',
    // By the verdict the marks show: a pass that no shortcut check backs sorts as inconclusive.
    accessorFn: (row) => (row.qa ? gateRank(row.qa) : undefined),
    sortUndefined: 'last',
    header: () => (
      <ColumnHead label="QA gate" tip="Reference passes, empty answer scores 0, shortcuts are caught" />
    ),
    // A dash while the reports load, or after they failed to (the page says which).
    cell: ({ row }) =>
      row.original.qa === undefined ? <Dash /> : <GateTicks report={row.original.qa ?? undefined} compact />,
    meta: { className: 'whitespace-nowrap' },
  },
  {
    id: 'last',
    accessorFn: (row) => (row.attempts ? lastJudged(row.attempts)?.score : undefined) ?? undefined,
    sortUndefined: 'last',
    header: () => (
      <>
        <span className={WIDE_ONLY}>Last judged run</span>
        <span className={NARROW_ONLY}>Score</span>
      </>
    ),
    // A dash while the traces and runs load, or after they failed to.
    cell: ({ row }) => (row.original.attempts ? <LastRun attempts={row.original.attempts} /> : <Dash />),
  },
];

interface EnvTableProps {
  rows: EnvRow[];
  loading: boolean;
  /** Why the registry's list could not be loaded. */
  error: string | undefined;
  onOpen: (env: EnvRow) => void;
  /** Clears the search and filters; undefined when the registry itself is empty. */
  onClear: (() => void) | undefined;
}

/** The catalog table; Enter or click opens an environment's page. */
export function EnvTable({ rows, loading, error, onOpen, onClear }: EnvTableProps) {
  return (
    <DataTable
      label="Environments"
      data={rows}
      columns={columns}
      onRowAction={onOpen}
      pageSize={50}
      empty={
        error ? (
          <TableLoadError what="environments" error={error} />
        ) : loading ? (
          <Loading label="Loading environments" />
        ) : onClear ? (
          <EmptyState title="No environment matches.">
            <Button variant="ghost" size="sm" onClick={onClear}>
              Clear the search and filters
            </Button>
          </EmptyState>
        ) : (
          <EmptyState title="No environments are registered yet.">
            Add one as docs/environments/built-ins.md describes, then reload.
          </EmptyState>
        )
      }
    />
  );
}
