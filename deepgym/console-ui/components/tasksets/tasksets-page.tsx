'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { Button } from '@/components/affect/button-clean';
import { LatestRuns, LISTED_RUNS } from '@/components/sandboxes/latest-runs';
import { Card } from '@/components/ui/card';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { LoadError, TableLoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { ScoreChip } from '@/components/ui/status-badge';
import { useApi } from '@/lib/api';
import { timeAgo } from '@/lib/format';
import type { RunPage, TaskSetPage, TaskSetSummary } from '@/lib/types';
import { useHotkey } from '@/lib/use-hotkey';
import { usePagedApi } from '@/lib/use-paged-api';
import { usePhone } from '@/lib/use-phone';
import { useQueryParam } from '@/lib/use-query-param';
import { HarborImportDialog } from './harbor-import-dialog';
import { SolverName } from './solver-name';
import { TaskSetDialog } from './taskset-dialog';
import { TaskSetsStats } from './tasksets-stats';

const columns: ColumnDef<TaskSetSummary>[] = [
  {
    id: 'name',
    header: 'Task set',
    // One line: the name (a `NameLine`), then the description in quiet text in the room the name
    // leaves, cut where it does not fit with its full text on hover. A narrow table shows the name alone.
    cell: ({ row }) => (
      <span className="flex items-baseline gap-2">
        <NameLine text={row.original.name} className="min-w-0 text-body-2-medium text-text-primary" />
        {row.original.description && (
          <NameLine
            text={row.original.description}
            className="hidden w-0 max-w-96 grow text-caption-1-regular text-text-tertiary @2xl:block"
          />
        )}
      </span>
    ),
    meta: { className: NAME_CELL },
  },
  {
    id: 'environments',
    header: 'Environments',
    cell: ({ row }) => row.original.environments.length,
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'attempts',
    header: 'Attempts',
    cell: ({ row }) => row.original.attempts,
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'best',
    header: 'Best model',
    cell: ({ row }) => {
      const { best_model: best, best_mean_score: score } = row.original;
      if (!best || score === null) return <span className="text-text-tertiary">-</span>;
      return (
        <span className="flex min-w-0 items-center gap-2">
          <ScoreChip score={score} />
          <SolverName solver={best} />
        </span>
      );
    },
    // A least width, since the name column takes all the spare room, and padding for the model and
    // its agent: a line each, or wrapped where `NameLine` wraps, which leaves the set its name there.
    meta: { className: 'min-w-44 py-1.5' },
  },
  {
    id: 'updated',
    header: 'Updated',
    cell: ({ row }) => timeAgo(row.original.updated_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary', hideBelow: '40rem' },
  },
];

/**
 * The headline over every task set, the task sets a server page at a time, each with its best
 * model, and the newest runs. New task set (?new=) groups environments; Import from Harbor
 * (?import=) makes one from a local folder of Harbor tasks.
 */
export function TaskSetsPage() {
  const router = useRouter();
  const [creating, setCreating] = useQueryParam('new');
  const [importing, setImporting] = useQueryParam('import');
  useHotkey('n', () => setCreating('1'), creating === null && importing === null);
  const { data, error, paging } = usePagedApi<TaskSetPage>('/tasksets', 10_000);
  // The headline adds up every task set on each poll, the table's page being one of many. Past a
  // few thousand sets that wants a totals route on the server.
  const all = useApi<TaskSetPage>('/tasksets', 10_000);
  // Reference and pasted runs are attempts too: the newest of them, once there is a set to attempt.
  const runs = useApi<RunPage>(data?.total ? `/runs?limit=${LISTED_RUNS}` : null, 10_000);
  const open = (taskset: { id: string }) => router.push(`/tasksets/detail/?id=${taskset.id}`);
  // A phone's top bar has room for the one button, so there the import is the first row of the page.
  const phone = usePhone();
  const importButton = (
    <Button variant="secondary" size="sm" onClick={() => setImporting('harbor')}>
      Import from Harbor
    </Button>
  );

  return (
    <>
      <PageHeader
        title="Task sets"
        description="Group environments, then rank the models that attempted them. Reference and pasted runs show as their own rows."
        actions={
          <>
            {!phone && importButton}
            <Button size="sm" onClick={() => setCreating('1')}>
              New task set
            </Button>
          </>
        }
      />
      <div className="flex flex-col gap-3">
        {phone && <div>{importButton}</div>}
        {data && <LoadError what="the task sets" error={error} stale />}
        {/* Totals that did not load have no dashes to wait behind: the table says why under them. */}
        {(all.data || !all.error) && <TaskSetsStats tasksets={all.data?.tasksets} />}
        <Card flush>
          <DataTable
            label="Task sets"
            data={data?.tasksets ?? []}
            columns={columns}
            serverPaging={paging}
            onRowAction={open}
            empty={
              data ? (
                // The two ways to start are the buttons in the header, so the line only names them.
                <EmptyState title="No task sets yet">
                  Use Import from Harbor to bring in a folder of tasks, or New task set (press N) to pick
                  environments.
                </EmptyState>
              ) : error ? (
                <TableLoadError what="task sets" error={error} />
              ) : (
                <Loading label="Loading task sets" />
              )
            }
          />
        </Card>
        {data?.total ? <LatestRuns page={runs.data} error={runs.error} /> : null}
      </div>
      <TaskSetDialog open={creating !== null} onClose={() => setCreating(null)} onSaved={open} />
      <HarborImportDialog open={importing !== null} onClose={() => setImporting(null)} onImported={open} />
    </>
  );
}
