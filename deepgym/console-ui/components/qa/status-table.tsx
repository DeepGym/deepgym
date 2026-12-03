'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { type ReactNode, useMemo } from 'react';
import { GateTicks } from '@/components/environments/gate-ticks';
import { Card } from '@/components/ui/card';
import { CountFilter } from '@/components/ui/count-filter';
import { Dash } from '@/components/ui/dash';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { DETAILS_CELL, nameWithDetails } from '@/components/ui/name-column';
import { QANotChecked, QAStatusBadge } from '@/components/ui/status-badge';
import { timeAgo } from '@/lib/format';
import {
  COVERAGE_FILTERS,
  COVERAGE_LABEL,
  type CoverageFilter,
  type CoverageRow,
  coverageShown,
  coverageSummary,
} from './coverage';
import { gateRank, gateReason, reportHref, shortcutGapReason } from './gate';
import { ShortcutGap } from './gate-rows';

/**
 * Why a row has its status. A report that is inconclusive for want of a shortcut check names its
 * skipped checks, as every row of such a report does; any other gives its own reason. Nothing for
 * an environment without a report.
 */
const reason = ({ report }: CoverageRow): ReactNode =>
  report && (shortcutGapReason(report) === null ? gateReason(report) : <ShortcutGap report={report} />);

/** A phone keeps the environment and its status, with the reason under the name; the columns come back with room. */
const columns: ColumnDef<CoverageRow>[] = [
  nameWithDetails<CoverageRow>('Environment', reason),
  {
    id: 'status',
    // By how much a row needs a look: failed, inconclusive, passed, skipped, then not checked.
    accessorFn: (row) => (row.report ? gateRank(row.report) : undefined),
    sortUndefined: 'last',
    header: 'Status',
    cell: ({ row }) =>
      row.original.status === 'unchecked' ? <QANotChecked /> : <QAStatusBadge status={row.original.status} />,
    meta: { className: 'min-w-28' },
  },
  {
    id: 'gate',
    header: 'Gate',
    enableSorting: false,
    // The three controls of a report a check ran for. The status says the rest: a skipped report has no control to mark.
    cell: ({ row }) => {
      const { report, status } = row.original;
      return report && status !== 'skip' ? <GateTicks report={report} /> : <Dash />;
    },
    meta: { className: 'whitespace-nowrap', hideBelow: '56rem' },
  },
  {
    id: 'reason',
    header: 'Reason',
    enableSorting: false,
    cell: ({ row }) => reason(row.original) || <Dash />,
    meta: DETAILS_CELL,
  },
  {
    id: 'checked',
    accessorFn: (row) => row.report?.created_at,
    sortUndefined: 'last',
    header: 'Checked',
    cell: ({ row }) => (row.original.report ? timeAgo(row.original.report.created_at) : <Dash />),
    meta: { className: 'whitespace-nowrap text-text-secondary', hideBelow: '56rem' },
  },
];

interface StatusTableProps {
  /** A row for every environment, whatever the filter shows. */
  rows: CoverageRow[];
  filter: CoverageFilter;
  onFilter: (filter: CoverageFilter) => void;
}

/**
 * The QA status of every environment, the ones that need a look first, behind a filter with a
 * count per status. The line beside the filter counts the environments a check ran for against all
 * of them, whatever the filter shows. Enter or click opens an environment's report.
 */
export function StatusTable({ rows, filter, onFilter }: StatusTableProps) {
  const router = useRouter();
  // The same rows for the same filter: the table goes back to its first page when its rows change.
  const shown = useMemo(() => rows.filter((row) => coverageShown(row, filter)), [rows, filter]);
  return (
    <Card flush>
      <div className="flex flex-wrap items-center gap-2 p-3">
        <CountFilter
          label="QA status"
          options={COVERAGE_FILTERS.map((value) => ({
            value,
            label: COVERAGE_LABEL[value],
            count: rows.filter((row) => coverageShown(row, value)).length,
          }))}
          value={filter}
          onChange={onFilter}
        />
        <span className="ms-auto text-caption-1-medium text-text-tertiary tabular-nums">
          {coverageSummary(rows)}
        </span>
      </div>
      <DataTable
        label="QA status by environment"
        data={shown}
        columns={columns}
        initialSort={[{ id: 'status', desc: false }]}
        pageSize={50}
        onRowAction={(row) => router.push(reportHref(row.id))}
        empty={
          <EmptyState title="No environment matches this filter">
            Choose All to see every environment.
          </EmptyState>
        }
      />
    </Card>
  );
}
