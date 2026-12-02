'use client';

import { RiSearchLine, RiTimelineView } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Input } from '@/components/base/input/input';
import {
  SegmentedControl,
  SegmentedControlItem,
} from '@/components/base/segmented-control/segmented-control';
import { Card } from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { ScoreBar } from '@/components/ui/score-bar';
import { formatDuration } from '@/lib/format';
import { TRACE_FILTERS, type TraceFilter, traceShown } from '@/lib/job-stats';
import type { JobDetail, JobEpisode } from '@/lib/types';
import { EpisodeChip, traceHref } from './results-grid';

type TraceRow = JobEpisode & { id: string };

const FILTER_LABEL: Record<TraceFilter, string> = {
  all: 'All',
  passed: 'Passed',
  failed: 'Failed',
  'no-verdict': 'No verdict',
};
const mono = 'font-mono text-text-secondary';

const columns: ColumnDef<TraceRow>[] = [
  {
    id: 'environment',
    accessorKey: 'environment',
    header: 'Environment',
    meta: { className: 'font-mono text-body-2-medium text-text-primary' },
  },
  {
    id: 'repeat',
    accessorKey: 'repeat',
    header: '#',
    cell: ({ row }) => row.original.repeat + 1,
    meta: { align: 'end', className: mono },
  },
  {
    id: 'verdict',
    header: 'Verdict',
    enableSorting: false,
    cell: ({ row }) => <EpisodeChip episode={row.original} />,
  },
  {
    id: 'score',
    accessorKey: 'score',
    header: 'Reward',
    cell: ({ row }) => <ScoreBar score={row.original.score} />,
  },
  { id: 'termination', accessorKey: 'termination', header: 'Stopped', meta: { className: mono } },
  {
    id: 'error',
    header: 'Error',
    enableSorting: false,
    cell: ({ row }) => [row.original.error_type, row.original.error].filter(Boolean).join(': '),
    meta: {
      className: 'min-w-60 whitespace-pre-wrap break-words text-caption-1-medium text-text-error-primary',
    },
  },
  {
    id: 'duration',
    accessorKey: 'duration_ms',
    header: 'Duration',
    cell: ({ row }) => formatDuration(row.original.duration_ms),
    meta: { align: 'end', className: mono },
  },
  {
    id: 'trace',
    accessorKey: 'trace_id',
    header: 'Trace',
    enableSorting: false,
    cell: ({ row }) => row.original.trace_id ?? '-',
    meta: { className: 'font-mono text-caption-1-medium text-text-tertiary' },
  },
];

/**
 * Every run of the job with its trace: filter by verdict, search, sort by any column header;
 * Enter or click opens the trace in the inspector. Runs without a verdict are their own filter,
 * never failures.
 */
export function JobTraces({ job }: { job: JobDetail }) {
  const router = useRouter();
  const [filter, setFilter] = useState<TraceFilter>('all');
  const [query, setQuery] = useState('');
  const rows: TraceRow[] = job.episodes.map((episode) => ({
    ...episode,
    id: `${episode.environment}#${episode.repeat}`,
  }));
  const shown = rows.filter((row) => traceShown(row, filter, query));

  return (
    <Card flush>
      <div className="flex flex-wrap items-center gap-2 p-3">
        <div className="scrollbar-thin max-w-full overflow-x-auto">
          <SegmentedControl
            aria-label="Verdict"
            selectedKeys={[filter]}
            onSelectionChange={(keys) => setFilter([...keys][0] as TraceFilter)}
          >
            {TRACE_FILTERS.map((value) => (
              <SegmentedControlItem key={value} id={value}>
                {FILTER_LABEL[value]} {rows.filter((row) => traceShown(row, value, '')).length}
              </SegmentedControlItem>
            ))}
          </SegmentedControl>
        </div>
        <Input
          size="small"
          leadingIcon={RiSearchLine}
          placeholder="Search environment, error or trace"
          aria-label="Search traces"
          value={query}
          onChange={setQuery}
          className="w-64 max-w-full"
        />
        <span className="ms-auto font-mono text-caption-1-medium text-text-tertiary">
          {shown.length} of {rows.length} runs
        </span>
      </div>
      <DataTable
        label="Traces"
        data={shown}
        columns={columns}
        onRowAction={(row) => row.trace_id && router.push(traceHref(row.trace_id))}
        empty={
          <EmptyState icon={RiTimelineView} title="No runs match">
            Change the verdict filter or the search.
          </EmptyState>
        }
      />
    </Card>
  );
}
