'use client';

import { RiShieldCheckLine } from '@remixicon/react';
import type { ColumnDef } from '@tanstack/react-table';
import { CodeBlock } from '@/components/primitives/code-block';
import { Card } from '@/components/ui/card';
import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { PageHeader } from '@/components/ui/page-header';
import { QAStatusBadge } from '@/components/ui/status-badge';
import { useApi } from '@/lib/api';
import { timeAgo } from '@/lib/format';
import type { QAReport } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { QADrawer } from './qa-drawer';

type QARow = QAReport & { id: string };

const STATUS_ORDER = { fail: 0, inconclusive: 1, skip: 2, pass: 3 };

const columns: ColumnDef<QARow>[] = [
  { id: 'id', accessorKey: 'id', header: 'Environment', meta: { className: 'font-mono text-text-primary' } },
  {
    id: 'status',
    accessorFn: (row) => STATUS_ORDER[row.status],
    header: 'Result',
    cell: ({ row }) => <QAStatusBadge status={row.original.status} />,
  },
  {
    id: 'checks',
    accessorFn: (row) => row.checks.filter((check) => check.passed).length / (row.checks.length || 1),
    header: 'Checks passed',
    cell: ({ row }) =>
      `${row.original.checks.filter((check) => check.passed).length} / ${row.original.checks.length}`,
    meta: { className: 'font-mono text-text-secondary' },
  },
  {
    id: 'failed',
    accessorFn: (row) =>
      row.checks
        .filter((check) => check.status === 'fail')
        .map((check) => check.name)
        .join(', '),
    header: 'Failing',
    enableSorting: false,
    meta: { className: 'font-mono text-caption-1-medium text-text-error-primary' },
  },
  {
    id: 'created',
    accessorKey: 'created_at',
    header: 'Checked',
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: { align: 'end', className: 'whitespace-nowrap text-text-secondary' },
  },
];

const QA_COMMAND = 'deepgym qa --all';

/** What QA is and how to run it, for a console with no reports yet. */
function NoReports() {
  return (
    <>
      <EmptyState icon={RiShieldCheckLine} title="No QA reports yet">
        QA checks that an environment is fit to train on before you spend compute on it: its reference
        solution scores 1.0 on every rerun, empty and stub solutions earn nothing, and heuristic reward hacks
        fail. Multi-turn environments replay their reference episode and an agent that quits at once. Check
        every registered environment with:
      </EmptyState>
      <CodeBlock code={QA_COMMAND} filename="terminal" plain className="mx-auto max-w-2xl" />
      <p className="mx-auto mt-3 max-w-2xl text-center text-body-2-regular text-text-secondary">
        Reports land in <code className="font-mono text-text-primary">~/.deepgym/qa/</code> (or{' '}
        <code className="font-mono text-text-primary">$DEEPGYM_QA_DIR</code>) and show up here. Check one
        environment with <code className="font-mono text-text-primary">deepgym qa &lt;name&gt;</code>.
      </p>
    </>
  );
}

/** `deepgym qa` verdicts, one per environment, failures first; a row opens its checks (?env=). */
export function QAPage() {
  const { data, error } = useApi<QAReport[]>('/qa', 15_000);
  const [selected, setSelected] = useQueryParam('env');
  const rows = (data ?? []).map((report) => ({ ...report, id: report.environment }));

  return (
    <>
      <PageHeader
        title="QA"
        description="Whether each environment is fit to train on: reference passes, stubs fail, reward hacks fail."
      />
      {rows.length > 0 ? (
        <Card flush>
          <DataTable
            label="QA reports"
            data={rows}
            columns={columns}
            onRowAction={(row) => setSelected(row.id)}
            initialSort={[{ id: 'status', desc: false }]}
          />
        </Card>
      ) : (
        <Card>
          {error ? (
            <EmptyState icon={RiShieldCheckLine} title="Could not load QA reports">
              {error}
            </EmptyState>
          ) : data ? (
            <NoReports />
          ) : (
            <Loading label="Loading QA reports" />
          )}
        </Card>
      )}
      <QADrawer report={rows.find((row) => row.id === selected) ?? null} onClose={() => setSelected(null)} />
    </>
  );
}
