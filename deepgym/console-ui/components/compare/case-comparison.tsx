'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useMemo } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { DataTable, NAME_CELL } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { ErrorTypeName } from '@/components/ui/explained-name';
import { Loading } from '@/components/ui/loading';
import { NameLine } from '@/components/ui/name-column';
import { LoadError } from '@/components/ui/not-loaded';
import { useApi } from '@/lib/api';
import type { RunDetail, RunSummary } from '@/lib/types';
import { type CaseDiff, type CaseVerdict, diffCases } from './compare';

const NOTE = 'px-4 pb-2 text-body-2-regular text-text-secondary';

/**
 * A case's verdict on one side, as a word in its verdict color and a dash when the run lacks the
 * case. A word, not a badge: the one colored badge of a row is its change.
 */
const VERDICT_TEXT: Record<CaseVerdict, string> = {
  pass: 'text-verdict-pass',
  fail: 'text-verdict-fail',
  'not judged yet': 'text-verdict-none',
  absent: 'text-text-tertiary',
};

const sideColumn = (side: 'a' | 'b'): ColumnDef<CaseDiff> => ({
  id: side,
  accessorKey: side,
  header: side.toUpperCase(),
  cell: ({ row }) => {
    const verdict = row.original[side];
    return <span className={VERDICT_TEXT[verdict]}>{verdict === 'absent' ? '-' : verdict}</span>;
  },
  meta: { className: 'whitespace-nowrap' },
});

const caseColumns: ColumnDef<CaseDiff>[] = [
  {
    id: 'case',
    accessorKey: 'id',
    header: 'Case',
    cell: ({ row }) => <NameLine text={row.original.id} className="block" />,
    meta: { className: `${NAME_CELL} font-mono text-text-primary` },
  },
  sideColumn('a'),
  sideColumn('b'),
  {
    id: 'change',
    accessorKey: 'change',
    header: 'Change',
    cell: ({ row }) => {
      const { change } = row.original;
      if (change !== 'now fails' && change !== 'now passes') {
        return <span className="text-text-secondary">{change}</span>;
      }
      return <Badge tone={change === 'now fails' ? 'danger' : 'success'}>{change}</Badge>;
    },
    meta: { className: 'whitespace-nowrap' },
  },
];

interface CaseComparisonProps {
  a: RunSummary;
  b: RunSummary;
  /** The environment differs between the two runs, so their cases may not be the same checks. */
  changed: boolean;
}

/** The cases of one run of A against one run of B, the ones that changed first. */
export function CaseComparison({ a, b, changed }: CaseComparisonProps) {
  const detailA = useApi<RunDetail>(`/runs/${a.id}`);
  const detailB = useApi<RunDetail>(`/runs/${b.id}`);
  // The same rows for the same two runs: the table goes back to its first page when its rows
  // change, and the page around it renders again when a filter of the task table does.
  const [runA, runB] = [detailA.data, detailB.data];
  const rows = useMemo(() => (runA && runB ? diffCases(runA, runB) : []), [runA, runB]);
  const error = detailA.error ?? detailB.error;
  if (error) {
    return (
      <div className="px-4 pb-3">
        <LoadError what="the cases" error={error} />
      </div>
    );
  }
  if (!runA || !runB) {
    return (
      <div className="px-4">
        <Loading label="Loading cases" />
      </div>
    );
  }

  const sides = [
    ['A', runA],
    ['B', runB],
  ] as const;
  return (
    <>
      {sides.map(
        ([side, run]) =>
          // The same test as the case diff, so every "not judged yet" in the table has its reason here.
          !run.has_verdict && (
            <p key={side} className={NOTE}>
              The run of {side} has no verdict
              {run.error_type && (
                <>
                  {' ('}
                  <ErrorTypeName errorType={run.error_type} hasVerdict={run.has_verdict} />)
                </>
              )}
              , so its cases were not judged.
            </p>
          ),
      )}
      {changed && (
        <p className={NOTE}>
          The environment changed between A and B, so cases with the same name may not be the same check.
        </p>
      )}
      {rows.length === 0 ? (
        <div className="px-4">
          <EmptyState title="These runs report no cases, so there is nothing to compare case by case" />
        </div>
      ) : (
        <DataTable label="Cases" data={rows} columns={caseColumns} pageSize={25} />
      )}
    </>
  );
}
