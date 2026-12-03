'use client';

import { CopyButton } from '@/components/ui/copy-button';
import { formatDuration } from '@/lib/format';
import type { TraceDetail } from '@/lib/types';

interface Fact {
  label: string;
  value: string | number | boolean | null | undefined;
  /** Offer a copy button (ids, hashes, digests). */
  copy?: boolean;
}

const shown = (value: Fact['value']) =>
  value === null || value === undefined || value === '' ? null : String(value);

/** The file hashes a trace records of its environment, each with the label it is listed under. */
export const ENV_HASHES = [
  ['environment_sha256', 'environment'],
  ['task_sha256', 'task'],
  ['verifier_sha256', 'verifier'],
  ['step_verifier_sha256', 'step verifier'],
  ['reference_sha256', 'reference'],
] as const;

function Facts({ title, facts }: { title: string; facts: Fact[] }) {
  return (
    <section>
      <h3 className="mb-2 text-section-label text-text-tertiary">{title}</h3>
      <dl className="grid grid-cols-[minmax(6rem,auto)_minmax(0,1fr)] gap-x-4 gap-y-1.5 text-caption-1-medium">
        {facts.map(({ label, value, copy }) => {
          const text = shown(value);
          return (
            <div key={label} className="group col-span-2 grid grid-cols-subgrid items-start">
              <dt className="pt-0.5 text-text-tertiary">{label}</dt>
              <dd className="flex min-w-0 items-start gap-1">
                <span
                  className={
                    text === null
                      ? 'pt-0.5 text-text-tertiary'
                      : 'pt-0.5 font-mono break-all text-text-primary'
                  }
                >
                  {text ?? '-'}
                </span>
                {copy && text !== null && (
                  <CopyButton
                    text={text}
                    label={`Copy ${label}`}
                    className="shrink-0 opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
                  />
                )}
              </dd>
            </div>
          );
        })}
      </dl>
    </section>
  );
}

/** Every provenance and result fact of the trace, as labelled values with ids and hashes copyable. */
export function InfoTab({ detail }: { detail: TraceDetail }) {
  const { trace } = detail;
  const { env, agent, ...run } = trace.provenance;
  const result = trace.result;
  const sampling = Object.entries(agent.sampling).map(([key, value]) => `${key}=${value}`);
  return (
    <div className="flex flex-col gap-5">
      <Facts
        title="Trace"
        facts={[
          { label: 'trace id', value: trace.trace_id, copy: true },
          { label: 'schema', value: trace.schema_version },
          { label: 'status', value: trace.status },
          { label: 'started', value: run.started_at },
          { label: 'finished', value: trace.finished_at },
          { label: 'episode error', value: trace.error },
        ]}
      />
      <Facts
        title="Environment"
        facts={[
          { label: 'name', value: env.name },
          { label: 'variant', value: env.variant },
          { label: 'seed', value: env.seed },
          ...ENV_HASHES.map(([key, label]) => ({ label, value: env[key], copy: true })),
          { label: 'image', value: env.image, copy: true },
          {
            label: 'image digest',
            value: env.image_digest ?? env.digest_unavailable,
            copy: env.image_digest !== null,
          },
          { label: 'snapshot', value: env.snapshot, copy: true },
        ]}
      />
      <Facts
        title="Agent"
        facts={[
          { label: 'name', value: agent.name },
          { label: 'version', value: agent.version },
          { label: 'model', value: agent.model, copy: true },
          { label: 'sampling', value: sampling.join(', ') },
        ]}
      />
      <Facts
        title="Run"
        facts={[
          { label: 'provider', value: run.provider },
          { label: 'deepgym', value: run.deepgym_version },
          { label: 'commit', value: run.deepgym_commit, copy: true },
          { label: 'uncommitted changes', value: run.deepgym_dirty },
          { label: 'sandbox', value: result?.sandbox_id, copy: true },
          { label: 'isolation', value: result?.isolation },
          { label: 'exit code', value: result?.exit_code },
          { label: 'verifier time', value: result ? formatDuration(result.execution_time_ms) : null },
          { label: 'verifier seed', value: result?.seed },
          { label: 'truncated', value: result?.truncated },
          { label: 'error type', value: result?.error_type },
          { label: 'metrics', value: result?.metrics ? JSON.stringify(result.metrics) : null },
        ]}
      />
    </div>
  );
}
