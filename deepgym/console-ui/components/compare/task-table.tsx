'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { Badge, type BadgeTone } from '@/components/affect/badge-clean';
import { Card } from '@/components/ui/card';
import { ColumnHead } from '@/components/ui/column-head';
import { CountFilter } from '@/components/ui/count-filter';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { NameLine } from '@/components/ui/name-column';
import { formatCount, formatScore, plural } from '@/lib/format';
import type { CompareFlip, CompareTask, CompareTaskSide } from '@/lib/types';
import {
  sideLine,
  TASK_FILTERS,
  type TaskFilter,
  taskDelta,
  taskOrder,
  taskShown,
  taskState,
} from './compare';
import { DeltaText } from './delta-text';

/** A task as a table row. */
type Row = CompareTask & { id: string };

const FILTER_LABEL: Record<TaskFilter, string> = {
  all: 'All',
  flipped: 'Flipped',
  regressed: 'Regressed',
  improved: 'Improved',
  'not-compared': 'Not compared',
};

/** The one colored badge of a row: a task that moved. One that held on both sides stays neutral. */
const FLIP_TONE: Record<CompareFlip, BadgeTone> = {
  regressed: 'danger',
  improved: 'success',
  mixed: 'warning',
  both_solved: 'neutral',
  both_failed: 'neutral',
};

/** Solved of judged attempts, with the attempts nothing judged counted beside it, never among the failures. */
function Solved({ side }: { side: CompareTaskSide | null }) {
  if (!side?.no_verdict) return sideLine(side);
  // The count stays with its words when a narrow cell wraps.
  const unjudged = <span className="whitespace-nowrap text-verdict-none">{side.no_verdict} no verdict</span>;
  // With nothing judged there is no count to put it beside.
  if (!side.attempts) return unjudged;
  return (
    <>
      {sideLine(side)}, {unjudged}
    </>
  );
}

const SCORE_TIP =
  'Mean score of the judged attempts. An attempt without a verdict is left out, never counted as 0.';

// In every figure column a task with nothing to sort by sorts last whichever way, never as the least.
function sideColumns(side: 'a' | 'b'): ColumnDef<Row>[] {
  const label = side.toUpperCase();
  return [
    {
      id: `${side}-solved`,
      accessorFn: (row) => row[side]?.solve_rate ?? undefined,
      sortUndefined: 'last',
      header: `${label} solved`,
      cell: ({ row }) => <Solved side={row.original[side]} />,
      meta: { align: 'end', className: 'tabular-nums whitespace-nowrap', hideBelow: '40rem' },
    },
    {
      id: `${side}-score`,
      accessorFn: (row) => row[side]?.mean_score ?? undefined,
      sortUndefined: 'last',
      header: () => <ColumnHead label={`${label} score`} tip={SCORE_TIP} />,
      cell: ({ row }) => formatScore(row.original[side]?.mean_score),
      meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '56rem' },
    },
  ];
}

const deltaColumn = (unit: 'rate' | 'score', header: string): ColumnDef<Row> => ({
  id: unit,
  accessorFn: (row) => (unit === 'rate' ? row.delta : row.score_delta) ?? undefined,
  sortUndefined: 'last',
  header,
  cell: ({ row }) => <DeltaText delta={taskDelta(row.original, unit)} />,
  meta: { align: 'end', className: 'tabular-nums whitespace-nowrap', hideBelow: '56rem' },
});

const columns: ColumnDef<Row>[] = [
  {
    id: 'task',
    accessorKey: 'key',
    header: 'Task',
    cell: ({ row }) => (
      <>
        <NameLine text={row.original.key} className="block" />
        {/* A table too narrow for the two Solved columns says them here, no verdict counts included. */}
        <span className="hidden flex-wrap gap-x-3 font-sans text-caption-1-regular whitespace-normal text-text-secondary tabular-nums @max-[40rem]:flex">
          <span>
            A <Solved side={row.original.a} />
          </span>
          <span>
            B <Solved side={row.original.b} />
          </span>
        </span>
      </>
    ),
    meta: {
      className: `${NAME_CELL} font-mono text-body-2-medium text-text-primary`,
    },
  },
  ...sideColumns('a'),
  ...sideColumns('b'),
  {
    id: 'change',
    accessorFn: taskState,
    header: 'Change',
    cell: ({ row }) => {
      const { flip } = row.original;
      const state = taskState(row.original);
      return flip ? (
        <Badge tone={FLIP_TONE[flip]}>{state}</Badge>
      ) : (
        // Not compared: the reason in words, and a dash for each delta.
        <span className="text-text-secondary">{state}</span>
      );
    },
    // A badge never wraps; the words for a task that was not compared may, in a narrow table only.
    meta: { className: 'min-w-24 @min-[56rem]:whitespace-nowrap' },
  },
  deltaColumn('rate', 'Solve rate'),
  deltaColumn('score', 'Score'),
];

interface TaskTableProps {
  tasks: CompareTask[];
  filter: TaskFilter;
  onFilter: (filter: TaskFilter) => void;
  /** The task whose checks are open, if any. */
  open: string | null;
  /** A row was chosen: its task key, or null when the open one was chosen again. */
  onOpen: (task: string | null) => void;
}

/**
 * Every task of the comparison, the ones that flipped first, behind a filter with a count per
 * choice. Enter or click opens a task's checks beside the table; the same again closes them.
 */
export function TaskTable({ tasks, filter, onFilter, open, onOpen }: TaskTableProps) {
  const rows = taskOrder(tasks)
    .filter((task) => taskShown(task, filter))
    .map((task) => ({ ...task, id: task.key }));

  return (
    <Card flush>
      <div className="flex flex-wrap items-center gap-2 p-3">
        <CountFilter
          label="Tasks shown"
          options={TASK_FILTERS.map((value) => ({
            value,
            label: FILTER_LABEL[value],
            count: tasks.filter((task) => taskShown(task, value)).length,
          }))}
          value={filter}
          onChange={onFilter}
        />
        <span className="ms-auto text-caption-1-medium text-text-tertiary">
          {!open && 'Select a task to see its checks. '}
          <span className="tabular-nums">
            {formatCount(rows.length)} of {plural(tasks.length, 'task')}
          </span>
        </span>
      </div>
      <DataTable
        label="Tasks"
        data={rows}
        columns={columns}
        currentId={open ?? undefined}
        onRowAction={(row) => onOpen(row.id === open ? null : row.id)}
        empty={<EmptyState title="No task matches this filter">Choose All to see every task.</EmptyState>}
      />
    </Card>
  );
}
