import { Metric, MetricStrip } from '@/components/ui/metric-strip';
import { StatusBadge, VerdictBadge } from '@/components/ui/status-badge';
import { formatDuration, formatScore } from '@/lib/format';
import type { RunDetail } from '@/lib/types';
import { runVerdict } from '@/lib/verdict';

/** One strip of the run's headline facts; the verdict carries the error type when there is one. */
export function RunSummary({ run }: { run: RunDetail }) {
  return (
    <MetricStrip>
      <Metric label="Status">
        <StatusBadge status={run.status} />
      </Metric>
      <Metric label="Score">
        <span className="font-mono tabular-nums">{formatScore(run.score)}</span>
      </Metric>
      <Metric label="Verdict">
        <VerdictBadge verdict={runVerdict(run)} />
      </Metric>
      <Metric label="Duration">
        <span className="font-mono">{formatDuration(run.duration_ms)}</span>
      </Metric>
      <Metric label="Provider">
        <span className="font-mono">
          {run.provider}
          {run.mode !== run.provider && <span className="text-text-tertiary"> ({run.mode})</span>}
        </span>
      </Metric>
    </MetricStrip>
  );
}
