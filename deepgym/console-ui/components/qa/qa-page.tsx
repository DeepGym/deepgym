'use client';

import { useRouter } from 'next/navigation';
import { useEffect } from 'react';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { LoadError } from '@/components/ui/not-loaded';
import { PageHeader } from '@/components/ui/page-header';
import { QAStatusBadge } from '@/components/ui/status-badge';
import { TextLink } from '@/components/ui/text-link';
import { useApi } from '@/lib/api';
import { timeAgo } from '@/lib/format';
import type { QAReport } from '@/lib/types';
import { useQueryParam } from '@/lib/use-query-param';
import { byAttention, gateHeadline, gateVerdict, reportHref } from './gate';
import { GateRows } from './gate-rows';

/**
 * One environment's gate: its name as the link to the full report, the verdict it is shown with,
 * that verdict in words with how many checks ran and how many were skipped, and the gate rows.
 */
function GateCard({ report }: { report: QAReport }) {
  return (
    <Card
      className="h-full"
      title={
        <TextLink href={reportHref(report.environment)} className="font-mono">
          {report.environment}
        </TextLink>
      }
      actions={<QAStatusBadge status={gateVerdict(report)} />}
      flush
    >
      <p className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 px-4 pb-2 text-caption-1-regular text-text-secondary">
        <span className="min-w-0 break-words">{gateHeadline(report)}</span>
        <span className="whitespace-nowrap text-text-tertiary">Checked {timeAgo(report.created_at)}</span>
      </p>
      <GateRows report={report} />
    </Card>
  );
}

function Reports({ reports }: { reports: QAReport[] }) {
  if (reports.length === 0) {
    return (
      <EmptyState title="No QA reports yet">
        <span>
          Run <code className="font-mono text-text-primary">deepgym qa --all</code> to check every
          environment.
        </span>
      </EmptyState>
    );
  }
  return (
    <ul aria-label="QA reports" className="grid grid-cols-[repeat(auto-fill,minmax(20rem,1fr))] gap-3">
      {byAttention(reports).map((report) => (
        <li key={report.environment} className="min-w-0">
          <GateCard report={report} />
        </li>
      ))}
    </ul>
  );
}

/** `deepgym qa` verdicts as one gate card per environment, the ones that need attention first. */
export function QAPage() {
  const { data, error } = useApi<QAReport[]>('/qa', 15_000);
  const router = useRouter();
  const [environment] = useQueryParam('env');
  // A report used to open over this list at ?env=. Those links now land on the report's own page.
  useEffect(() => {
    if (environment) router.replace(reportHref(environment));
  }, [environment, router]);

  return (
    <>
      <PageHeader
        title="QA"
        description="Whether each environment is fit to train on: its reference solution passes, and an empty answer or a shortcut earns nothing."
      />
      <LoadError what="QA reports" error={error} stale={Boolean(data)} className="mb-3" />
      {data ? <Reports reports={data} /> : !error && <Loading label="Loading QA reports" />}
    </>
  );
}
