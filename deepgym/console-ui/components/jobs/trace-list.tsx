'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import type { ReactNode } from 'react';
import { CopyButton } from '@/components/ui/copy-button';
import { DataTable, RowControl } from '@/components/ui/data-table';
import { environmentColumn } from '@/components/ui/name-column';
import { ScoreBar } from '@/components/ui/score-bar';
import { formatDuration } from '@/lib/format';
import { type Outcome, outcome } from '@/lib/job-stats';
import type { JobDetail, JobEpisode } from '@/lib/types';
import type { Tone } from '@/lib/verdict';
import { EpisodeChip, EpisodeError, traceHref } from './results-grid';
import { NUMBER } from './spend';

/** A job's run as a table row or a card; its id is the environment and repeat. */
export type EpisodeRow = JobEpisode & { id: string };

/** A job's runs as rows, in the job's own order. */
export const episodeRows = (job: JobDetail): EpisodeRow[] =>
  job.episodes.map((episode) => ({ ...episode, id: `${episode.environment}#${episode.repeat}` }));

/**
 * A run's repeat number. It stays in a narrow table: without it three runs of an environment read
 * the same.
 */
export const repeatColumn = <T extends { repeat: number }>(): ColumnDef<T> => ({
  id: 'repeat',
  accessorKey: 'repeat',
  header: '#',
  cell: ({ row }) => row.original.repeat + 1,
  meta: NUMBER,
});

/** The score band that has the color of each verdict; a run without one has no score to draw. */
const VERDICT_TONE: Partial<Record<Outcome, Tone>> = { pass: 'good', partial: 'warn', fail: 'bad' };

const columns: ColumnDef<EpisodeRow>[] = [
  environmentColumn<EpisodeRow>(),
  repeatColumn<EpisodeRow>(),
  {
    id: 'verdict',
    header: 'Verdict',
    enableSorting: false,
    // One badge per row; the Error column says why a run has no verdict.
    cell: ({ row }) => <EpisodeChip episode={row.original} />,
  },
  // A run with no score, stop reason or duration sorts last whichever way, never as the least.
  {
    id: 'score',
    accessorFn: (row) => row.score ?? undefined,
    sortUndefined: 'last',
    header: 'Score',
    // The bar takes the color of the badge beside it: amber for a partial run, whatever it scored.
    cell: ({ row }) => <ScoreBar score={row.original.score} tone={VERDICT_TONE[outcome(row.original)]} />,
    meta: { hideBelow: '40rem' },
  },
  {
    id: 'termination',
    accessorFn: (row) => row.termination ?? undefined,
    sortUndefined: 'last',
    header: 'Stopped',
    // A run that has not stopped has no reason yet: a dash, as for every missing figure of the table.
    cell: ({ row }) => row.original.termination ?? '-',
    meta: { className: 'font-mono whitespace-nowrap text-text-secondary', hideBelow: '56rem' },
  },
  {
    id: 'error',
    header: 'Error',
    enableSorting: false,
    cell: ({ row }) => <EpisodeError episode={row.original} />,
    // A path or a URL has no space to wrap at: it breaks where the line ends, so it never widens the table.
    meta: {
      className: 'min-w-60 wrap-anywhere whitespace-pre-wrap text-caption-1-regular text-text-secondary',
      hideBelow: '56rem',
    },
  },
  {
    id: 'duration',
    accessorFn: (row) => row.duration_ms ?? undefined,
    sortUndefined: 'last',
    header: 'Duration',
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: { ...NUMBER, hideBelow: '56rem' },
  },
  {
    id: 'trace',
    accessorKey: 'trace_id',
    header: 'Trace',
    enableSorting: false,
    // The first 8 characters name a trace. The whole id is in the tooltip and on the button beside
    // it, which is how a touch screen reaches it, and the search finds it.
    cell: ({ row }) =>
      row.original.trace_id ? (
        <span className="inline-flex items-center gap-1 align-middle">
          <span title={row.original.trace_id}>{row.original.trace_id.slice(0, 8)}</span>
          <RowControl>
            <CopyButton text={row.original.trace_id} label="Copy trace id" />
          </RowControl>
        </span>
      ) : (
        '-'
      ),
    meta: { className: 'font-mono text-caption-1-regular text-text-tertiary', hideBelow: '56rem' },
  },
];

/** The runs as a table, sortable by any column header; Enter or click opens the run's trace. */
export function TraceList({ rows, empty }: { rows: EpisodeRow[]; empty: ReactNode }) {
  const router = useRouter();
  return (
    <DataTable
      label="Traces"
      data={rows}
      columns={columns}
      onRowAction={(row) => row.trace_id && router.push(traceHref(row.trace_id))}
      empty={empty}
    />
  );
}
