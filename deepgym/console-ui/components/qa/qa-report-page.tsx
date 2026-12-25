'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { QATab } from '@/components/environments/qa-tab';
import { Card } from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { CheckName } from '@/components/ui/explained-name';
import { DETAILS_CELL, nameWithDetails } from '@/components/ui/name-column';
import { LoadError, NotLoaded } from '@/components/ui/not-loaded';
import { Notice, type NoticeTone } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { QAStatusBadge } from '@/components/ui/status-badge';
import { envPath, useApi } from '@/lib/api';
import { formatScore, timeAgo } from '@/lib/format';
import type { EnvironmentDetail, QACheck, QAReport, QAStatus } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { gateGroups, gateVerdict } from './gate';
import { GateRows, TraceLink } from './gate-rows';
import { Headline } from './report-line';

/** A check with the gate row it backs and the id the table keys its rows by. */
type CheckRow = QACheck & { id: string; gate: string };

/** A phone keeps the check and its status, with the details under the name; the columns come back with room. */
const COLUMNS: ColumnDef<CheckRow>[] = [
  nameWithDetails<CheckRow>(
    'Check',
    (check) => check.details,
    (check) => <CheckName name={check.name} cut />,
  ),
  {
    id: 'gate',
    accessorKey: 'gate',
    header: 'Gate',
    meta: { className: 'whitespace-nowrap text-text-secondary', hideBelow: '56rem' },
  },
  {
    // The server's status words sort by how much they need attention: fail, inconclusive, pass, skip.
    id: 'status',
    accessorKey: 'status',
    header: 'Status',
    cell: ({ row }) => <QAStatusBadge status={row.original.status} />,
    meta: { className: 'min-w-28' },
  },
  {
    id: 'details',
    accessorKey: 'details',
    header: 'Details',
    enableSorting: false,
    meta: DETAILS_CELL,
  },
];

/** Shown only when a check of the report carries a score: the server does not send one yet. */
const SCORE: ColumnDef<CheckRow> = {
  id: 'score',
  accessorFn: (row) => row.score ?? undefined,
  sortUndefined: 'last',
  header: 'Score',
  cell: ({ row }) => formatScore(row.original.score),
  meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '40rem' },
};

/** Shown only when a check of the report carries a trace id. */
const TRACE: ColumnDef<CheckRow> = {
  id: 'trace',
  header: 'Trace',
  enableSorting: false,
  cell: ({ row }) => <TraceLink check={row.original} />,
  meta: { className: 'whitespace-nowrap' },
};

const TONE: Record<QAStatus, NoticeTone> = {
  pass: 'success',
  fail: 'error',
  inconclusive: 'warning',
  skip: 'neutral',
};

function Report({ report }: { report: QAReport }) {
  const rows = gateGroups(report).flatMap((group) =>
    group.checks.map(
      (check, index): CheckRow => ({ ...check, id: `${group.key}:${index}`, gate: group.label }),
    ),
  );
  const columns = [
    ...COLUMNS,
    ...(rows.some((row) => typeof row.score === 'number') ? [SCORE] : []),
    ...(rows.some((row) => row.trace_id) ? [TRACE] : []),
  ];
  return (
    <>
      <Notice tone={TONE[gateVerdict(report)]} className="mb-3">
        <Headline report={report} />
      </Notice>
      <div className="grid grid-cols-1 items-start gap-3 xl:grid-cols-[22rem_minmax(0,1fr)]">
        <Card title="Gate" flush>
          {/* The table beside it has every check's details, so a row here keeps to its verdict. */}
          <GateRows report={report} details={false} />
        </Card>
        <Card title="Checks" flush>
          <DataTable
            label="Checks"
            data={rows}
            columns={columns}
            empty={
              <EmptyState title="This report has no checks">
                <span>
                  Run <code className="font-mono text-text-primary">deepgym qa {report.environment}</code> to
                  check it again.
                </span>
              </EmptyState>
            }
          />
        </Card>
      </div>
    </>
  );
}

/** One environment's QA report (?env=): its gate rows, then every check with what the server sent for it. */
export function QAReportPage() {
  const [environment] = useQueryParam('env');
  const { data, error, notFound } = useApi<QAReport[]>(
    environment ? `/qa?environment=${encodeURIComponent(environment)}` : null,
    15_000,
  );
  // The server answers a list: the environment's report, or nothing when it was never checked.
  const report = data?.at(0);
  // The mode that can check a gym follows from what it is, so one without a report is looked up. A
  // name the server does not know is not found. Any other failure leaves the mode unknown, so the
  // page gives no command then.
  const gym = useApi<EnvironmentDetail>(
    environment && data && !report ? `/environments/${envPath(environment)}` : null,
  );

  if (!environment || !data || notFound || gym.loading) {
    return (
      <NotLoaded
        title="Report"
        list={{ label: 'QA', href: '/qa/' }}
        id={environment}
        error={error}
        notFound={notFound}
      />
    );
  }

  return (
    <>
      <PageHeader
        breadcrumb={[{ label: 'QA', href: '/qa/' }]}
        title={environment}
        description={report ? `QA report, checked ${timeAgo(report.created_at)}` : 'QA report'}
      />
      <LoadError what="this QA report" error={error} stale className="mb-3" />
      {report ? (
        <Report report={report} />
      ) : gym.data ? (
        <QATab env={gym.data} report={null} error={undefined} />
      ) : gym.notFound ? (
        <EmptyState title={`No QA report for ${environment} yet`}>
          <span>
            Run <code className="font-mono text-text-primary">deepgym qa {environment}</code> to check it, or
            name its folder if it is not registered.
          </span>
        </EmptyState>
      ) : (
        <LoadError what="this environment, which has no QA report yet" error={gym.error} />
      )}
    </>
  );
}
