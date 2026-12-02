'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { AllLink } from '@/components/ui/all-link';
import { Card } from '@/components/ui/card';
import { CopyButton } from '@/components/ui/copy-button';
import { DataTable, NAME_CELL, RowControl } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { VerdictBadge } from '@/components/ui/status-badge';
import { VerdictBar, type VerdictTone } from '@/components/ui/verdict-bar';
import { timeAgo } from '@/lib/format';
import type { TracePage, TraceRow, TraceVerdict } from '@/lib/types';

/** How many of the newest traces the overview asks for: the bar counts every one of them. */
export const COUNTED_TRACES = 40;
/** How many of those are also listed as rows; the card's link says so and leads to all of them. */
const LISTED = 8;

/** The verdicts in the order the bar draws them, with the word and the fill of each. */
const VERDICTS: { verdict: TraceVerdict; tone: VerdictTone; word: string }[] = [
  { verdict: 'pass', tone: 'pass', word: 'pass' },
  { verdict: 'fail', tone: 'fail', word: 'fail' },
  { verdict: 'no_verdict', tone: 'none', word: 'no verdict' },
];

/**
 * The newest first, as the API sends them: sorting eight rows would only hide that order. A phone
 * keeps the name and the verdict.
 */
const columns: ColumnDef<TraceRow>[] = [
  {
    id: 'environment',
    header: 'Environment',
    enableSorting: false,
    // The environment's name; a trace without one shows the start of its id. Hover shows the whole
    // of either, and where nothing hovers the button beside a cut id copies the whole of it.
    cell: ({ row: { original: trace } }) =>
      trace.environment ? (
        <span title={trace.environment}>{trace.environment}</span>
      ) : (
        <span className="inline-flex items-center gap-1 align-middle">
          <span title={trace.id}>{trace.id.slice(0, 8)}</span>
          <RowControl>
            <CopyButton text={trace.id} label="Copy trace id" />
          </RowControl>
        </span>
      ),
    meta: { className: `${NAME_CELL} font-mono text-text-primary` },
  },
  {
    id: 'agent',
    header: 'Agent',
    enableSorting: false,
    cell: ({ row: { original: trace } }) => trace.model ?? trace.agent,
    meta: { className: 'text-text-secondary whitespace-nowrap', hideBelow: '40rem' },
  },
  {
    id: 'verdict',
    header: 'Verdict',
    enableSorting: false,
    cell: ({ row }) => <VerdictBadge verdict={row.original} />,
    meta: { className: 'min-w-28' },
  },
  {
    id: 'started',
    header: 'Started',
    enableSorting: false,
    cell: ({ row }) => timeAgo(row.original.started_at),
    meta: {
      align: 'end',
      className: 'min-w-28 whitespace-nowrap text-text-tertiary tabular-nums',
      hideBelow: '40rem',
    },
  },
];

interface RecentTracesProps {
  /** The newest traces, newest first; undefined while loading. */
  page: TracePage | undefined;
  error?: string;
}

/**
 * How the newest traces went, as one bar with its counts, then the latest few as rows that open
 * them. Where there are more traces than the bar counts, the title says how many it counts, and
 * where there are more than the rows, the link says how many of them are listed.
 */
export function RecentTraces({ page, error }: RecentTracesProps) {
  const router = useRouter();
  const traces = page?.traces ?? [];
  const listed = traces.slice(0, LISTED);
  const counts = Object.groupBy(traces, (trace) => trace.verdict);
  return (
    <Card
      title={
        <>
          Recent traces
          {page && page.total > traces.length && (
            <span className="ms-2 text-caption-1-regular text-text-tertiary">latest {traces.length}</span>
          )}
        </>
      }
      flush={traces.length > 0}
      actions={<AllLink href="/traces/" noun="traces" listed={listed.length} total={page?.total} />}
    >
      {traces.length ? (
        <>
          {/* 40px on one line: with the table's 32px head that is two rows of the list beside it. */}
          <VerdictBar
            className="min-h-10 px-4 pb-3"
            shares={VERDICTS.map(({ verdict, tone, word }) => ({
              tone,
              word,
              count: counts[verdict]?.length ?? 0,
            }))}
          />
          <DataTable
            label="Latest traces"
            data={listed}
            columns={columns}
            onRowAction={(trace) => router.push(`/traces/detail/?id=${encodeURIComponent(trace.id)}`)}
          />
          {page && page.unreadable > 0 && (
            <p className="border-t border-separator-border px-4 py-2 text-caption-1-regular text-text-secondary">
              {page.unreadable} trace {page.unreadable === 1 ? 'file' : 'files'} could not be read and{' '}
              {page.unreadable === 1 ? 'is' : 'are'} not counted here.
            </p>
          )}
        </>
      ) : error || page ? (
        <EmptyState title={error ? 'Could not load traces' : 'No traces yet'}>
          {error ?? 'Run a job, or record an agent with dg.trace, and its trace shows up here.'}
        </EmptyState>
      ) : (
        <Loading label="Loading traces" />
      )}
    </Card>
  );
}
