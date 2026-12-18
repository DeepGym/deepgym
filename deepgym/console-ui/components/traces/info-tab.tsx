'use client';

import { ErrorTypeName } from '@/components/ui/explained-name';
import { billedPlan } from '@/lib/billing';
import { formatCost, formatCount, formatDuration, totalTokens } from '@/lib/format';
import { reportedMs } from '@/lib/timing';
import type { RunResult, TraceDetail } from '@/lib/types';
import { type Fact, FactList } from './fact-list';
import { LogsTab } from './logs-tab';
import { judgedAgainst } from './provenance-facts';
import { SECTION, SECTION_TITLE } from './styles';
import { Timing } from './timing';

const ISOLATION: Record<NonNullable<RunResult['isolation']>, string> = {
  macos: 'sandbox-exec',
  bwrap: 'bwrap',
  none: 'none (unsandboxed)',
};

/** How the run was isolated: a local isolation, else the provider's sandbox. */
const isolation = (result: RunResult): string =>
  result.isolation === null ? 'provider sandbox' : ISOLATION[result.isolation];

/** A token count in full, or nothing when the trace has none. */
const tokenCount = (tokens: number | null | undefined) =>
  tokens === null || tokens === undefined ? null : formatCount(tokens);

function Facts({ title, facts }: { title: string; facts: Fact[] }) {
  return (
    <section className={SECTION}>
      <h2 className={SECTION_TITLE}>{title}</h2>
      <FactList facts={facts} />
    </section>
  );
}

interface InfoTabProps {
  detail: TraceDetail;
  /** 0-based position of the selected step, which the timing's list of steps marks. */
  selected: number;
  onSelect: (position: number) => void;
  /** The trace's logs go at the end: set where the page has no Logs tab to hold them. */
  withLogs: boolean;
}

/**
 * Every provenance, result and usage fact of the trace, as labelled values with ids and hashes
 * copyable, then where its time went. Token counts are exact here; the header leaves them out.
 */
export function InfoTab({ detail, selected, onSelect, withLogs }: InfoTabProps) {
  const { trace } = detail;
  const { env, agent, ...run } = trace.provenance;
  const { result, usage } = trace;
  const sampling = Object.entries(agent.sampling).map(([key, value]) => `${key}=${value}`);
  const verifierMs = result ? reportedMs(result.execution_time_ms) : null;
  // A CLI run's command line, flags and task included, and how it exited: its steps list its turns.
  const cli = detail.cli_turns ? trace.steps : [];
  return (
    <div className="flex flex-col gap-4">
      <Facts
        title="Trace"
        facts={[
          { label: 'Trace id', value: trace.trace_id, copy: true },
          { label: 'Schema', value: trace.schema_version },
          { label: 'Status', value: trace.status },
          { label: 'Started', value: run.started_at },
          { label: 'Finished', value: trace.finished_at },
          // Without an end event the error is the trace reader's guess that the process died, which
          // a running episode would be wrongly charged with.
          { label: 'Episode error', value: trace.finished_at === null ? null : trace.error },
        ]}
      />
      <Facts
        title="Environment"
        facts={[
          // As the trace recorded it, which can be an id: the page's top bar never shows one.
          { label: 'Name', value: env.name, copy: true },
          { label: 'Variant', value: env.variant },
          { label: 'Seed', value: env.seed },
          { label: 'Image', value: env.image, copy: true },
          ...judgedAgainst(trace.provenance),
        ]}
      />
      <Facts
        title="Agent"
        facts={[
          { label: 'Name', value: agent.name },
          { label: 'Version', value: agent.version },
          { label: 'Model', value: agent.model, copy: true },
          { label: 'Sampling', value: sampling.join(', ') },
          ...(cli.length
            ? [
                { label: 'Command', value: cli.map((step) => step.action.content).join('\n'), copy: true },
                {
                  label: 'Command exit code',
                  value: cli.map((step) => step.exit_code ?? 'not recorded').join(', '),
                },
              ]
            : []),
        ]}
      />
      <Facts
        title="Run"
        facts={[
          { label: 'Provider', value: run.provider },
          { label: 'DeepGym', value: run.deepgym_version },
          { label: 'Commit', value: run.deepgym_commit, copy: true },
          { label: 'Uncommitted changes', value: run.deepgym_dirty },
          { label: 'Sandbox', value: result?.sandbox_id, copy: true },
          { label: 'Isolation', value: result && isolation(result) },
          { label: 'Exit code', value: result?.exit_code },
          {
            label: 'Verifier time',
            value: verifierMs === null ? null : formatDuration(verifierMs),
            missing: result ? 'not reported' : undefined,
          },
          { label: 'Verifier seed', value: result?.seed },
          { label: 'Truncated', value: result?.truncated },
          {
            label: 'Error type',
            value: result?.error_type,
            show: (type) => <ErrorTypeName errorType={type} hasVerdict={result?.has_verdict ?? null} />,
          },
          { label: 'Metrics', value: result?.metrics ? JSON.stringify(result.metrics) : null },
        ]}
      />
      <Facts
        title="Usage"
        facts={[
          { label: 'Input tokens', value: tokenCount(usage?.input_tokens) },
          { label: 'Output tokens', value: tokenCount(usage?.output_tokens) },
          { label: 'Of them reasoning', value: tokenCount(usage?.reasoning_tokens) },
          { label: 'Cache read tokens', value: tokenCount(usage?.cache_read_tokens) },
          { label: 'Cache write tokens', value: tokenCount(usage?.cache_write_tokens) },
          { label: 'Tokens outside steps', value: tokenCount(totalTokens(trace.unattached_usage)) },
          // Without any usage the flag only means no call was marked incomplete, not that all reported.
          { label: 'Every call reported', value: usage && trace.usage_complete },
          {
            label: 'Cost',
            value: billedPlan(trace) ?? (trace.cost_usd === null ? null : formatCost(trace.cost_usd)),
            missing: 'No cost data',
          },
        ]}
      />
      <Timing trace={trace} selected={selected} onSelect={onSelect} />
      {withLogs && (
        <section aria-label="Logs" className={SECTION}>
          <h2 className={SECTION_TITLE}>Logs</h2>
          <LogsTab trace={trace} />
        </section>
      )}
    </div>
  );
}
