'use client';

import { CopyButton } from '@/components/ui/copy-button';
import { Metric, MetricStrip } from '@/components/ui/metric-strip';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { TraceStatusBadge, VerdictBadge } from '@/components/ui/status-badge';
import { formatDuration, formatScore, timeAgo } from '@/lib/format';
import { whyNoVerdict } from '@/lib/trace';
import type { RunResult, TraceDetail } from '@/lib/types';

const ISOLATION: Record<NonNullable<RunResult['isolation']>, string> = {
  macos: 'sandbox-exec',
  bwrap: 'bwrap',
  none: 'none (unsandboxed)',
};

/** How the run was isolated: a local isolation, else the provider's sandbox; unknown before a result. */
function isolation(result: RunResult | null): string {
  if (result === null) return '-';
  return result.isolation === null ? 'provider sandbox' : ISOLATION[result.isolation];
}

/**
 * Breadcrumb, who acted, and the trace's headline facts: status, verdict, score, provider,
 * isolation, time, steps. Without a verdict, one notice under the facts says why; the transcript
 * and the tabs do not repeat it.
 */
export function TraceHeader({ detail }: { detail: TraceDetail }) {
  const { trace } = detail;
  const { agent } = trace.provenance;
  const environment = detail.environment;
  const why = whyNoVerdict(detail);
  return (
    <>
      <PageHeader
        breadcrumb={[
          { label: 'Traces', href: '/traces/' },
          environment
            ? { label: environment, href: `/traces/?environment=${encodeURIComponent(environment)}` }
            : { label: 'unnamed environment' },
          { label: <span className="font-mono">{detail.id}</span> },
        ]}
        title={environment ?? 'Unnamed environment'}
        description={
          <>
            <span className="font-mono">
              {agent.name}
              {agent.version && ` ${agent.version}`}
            </span>
            {' with '}
            <span className="font-mono">{agent.model ?? 'no model recorded'}</span>, started{' '}
            {timeAgo(trace.provenance.started_at)}
          </>
        }
        actions={<CopyButton text={detail.id} label="Copy trace id" />}
      />
      <MetricStrip>
        <Metric label="Status">
          <TraceStatusBadge status={detail.status} />
        </Metric>
        <Metric label="Verdict">
          <VerdictBadge verdict={detail} />
        </Metric>
        <Metric label="Score">
          <span className="font-mono tabular-nums">{formatScore(detail.score)}</span>
        </Metric>
        <Metric label="Provider">
          <span className="font-mono">{trace.provenance.provider}</span>
        </Metric>
        <Metric label="Isolation">
          <span className={trace.result?.isolation === 'none' ? 'text-status-orange-text' : undefined}>
            {isolation(trace.result)}
          </span>
        </Metric>
        <Metric label="Duration">
          <span className="font-mono">{formatDuration(detail.duration_ms)}</span>
        </Metric>
        <Metric label="Steps">
          <span className="font-mono tabular-nums">{detail.steps}</span>
        </Metric>
      </MetricStrip>
      {why && (
        <Notice tone="neutral" className="mt-3">
          {why}
        </Notice>
      )}
    </>
  );
}
