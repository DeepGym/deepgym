'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useMemo } from 'react';
import { DataTable } from '@/components/ui/data-table';
import { nameWithDetails } from '@/components/ui/name-column';
import { PassBadge } from '@/components/ui/status-badge';
import { formatDuration, formatScore } from '@/lib/format';
import type { CaseResult } from '@/lib/types';
import { caseName, caseReason } from '@/lib/verdict';

type CaseRow = CaseResult & { id: string; name: string };

/**
 * What a case was given and why it came out as it did: whole, wrapped where it is long, never cut.
 * A token with no space in it breaks where the line ends, so it never widens the table.
 */
const TEXT = 'font-mono text-caption-1-medium wrap-anywhere whitespace-pre-wrap';

/** A phone keeps the case and its verdict, with the reason under the name; the columns come back with room. */
const columns: ColumnDef<CaseRow>[] = [
  nameWithDetails<CaseRow>('Case', caseReason),
  {
    id: 'passed',
    accessorFn: (row) => Number(row.passed),
    header: 'Verdict',
    cell: ({ row }) => <PassBadge passed={row.original.passed} />,
    meta: { className: 'min-w-16' },
  },
  {
    id: 'input',
    accessorKey: 'input_summary',
    header: 'Input',
    enableSorting: false,
    // Wide enough to read, and no wider than a third of the reason's room.
    meta: { className: `${TEXT} max-w-64 min-w-40 text-text-secondary`, hideBelow: '56rem' },
  },
  {
    id: 'details',
    accessorFn: caseReason,
    header: 'Details',
    enableSorting: false,
    cell: ({ row }) => (
      <span className={row.original.passed ? 'text-text-secondary' : 'text-text-primary'}>
        {caseReason(row.original)}
      </span>
    ),
    meta: { className: `${TEXT} w-full min-w-64`, hideBelow: '40rem' },
  },
  {
    id: 'score',
    accessorKey: 'score',
    header: 'Score',
    cell: ({ row }) => formatScore(row.original.score),
    meta: { align: 'end', className: 'tabular-nums', hideBelow: '40rem' },
  },
  {
    id: 'time',
    accessorKey: 'execution_time_ms',
    header: 'Time',
    cell: ({ row }) => formatDuration(row.original.execution_time_ms),
    meta: {
      align: 'end',
      className: 'whitespace-nowrap tabular-nums text-text-secondary',
      hideBelow: '56rem',
    },
  },
];

/** A case's own pass and score: grades, so only shown for a run that was judged. */
const GRADE_COLUMNS = new Set(['passed', 'score']);
const diagnosticColumns = columns.filter((column) => !GRADE_COLUMNS.has(column.id ?? ''));

interface CasesTableProps {
  cases: CaseResult[];
  /** False when nothing judged the run: each case keeps its input, details and time, without a verdict or score. */
  graded?: boolean;
}

/** Per-case verdicts with the reason for each; failures sort first. */
export function CasesTable({ cases, graded = true }: CasesTableProps) {
  // The same rows for the same cases: the table goes back to its first page when its rows change,
  // and the page around it renders again for reasons that are not the cases.
  const rows = useMemo(
    () => cases.map((item, index): CaseRow => ({ ...item, id: String(index), name: caseName(item, index) })),
    [cases],
  );
  return (
    <DataTable
      label="Test cases"
      data={rows}
      columns={graded ? columns : diagnosticColumns}
      initialSort={graded ? [{ id: 'passed', desc: false }] : []}
      pageSize={25}
    />
  );
}
