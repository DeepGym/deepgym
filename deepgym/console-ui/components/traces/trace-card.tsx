'use client';

import { TraceCard } from '@/components/jobs/trace-card';
import { JudgedScore, TraceStatusBadge } from '@/components/ui/status-badge';
import { useApi } from '@/lib/api';
import { stepScreenPath } from '@/lib/job-stats';
import { noVerdictHint } from '@/lib/trace';
import type { EnvironmentSummary, TraceRow } from '@/lib/types';
import { traceTitle } from './trace-name';
import { NoVerdictType, TraceVerdictBadge } from './trace-verdict';

// ponytail: a trace row says nothing of screens, so a trace counts as one of a desktop by its
// environment's kind, or by the library's computer agents for an environment the server does not
// list (an imported task). A kind or a screen count on the server's row would replace this.
const COMPUTER_AGENT = /ComputerAgent$/;

/**
 * The environments the server lists, whose kind says which cards show a screen: undefined while
 * they load, and none when they could not be read. Asked for only when `needed`.
 */
export function useEnvironments(needed: boolean): EnvironmentSummary[] | undefined {
  const { data, error } = useApi<EnvironmentSummary[]>(needed ? '/environments' : null);
  return data ?? (error ? [] : undefined);
}

interface TraceRowCardProps {
  trace: TraceRow;
  /** The environments the server lists (`useEnvironments`). */
  environments: EnvironmentSummary[];
}

/**
 * A listed trace as the card a job's run has: named as its page is (`traceTitle`), with the screen
 * it ended on when it ran on a desktop, its verdict, and why there is none on hover.
 */
export function TraceRowCard({ trace, environments }: TraceRowCardProps) {
  const { runner, environment } = traceTitle(trace);
  const kind = environments.find((item) => item.id === trace.environment)?.kind;
  const desktop = kind ? kind === 'computer-use' : COMPUTER_AGENT.test(trace.agent);
  return (
    <TraceCard
      traceId={trace.id}
      name={runner}
      description={environment}
      hint={noVerdictHint(trace) ?? undefined}
      screen={desktop ? { path: stepScreenPath(trace.id, trace.steps) } : undefined}
      steps={trace.steps}
      verdict={
        // The verdict has the color and the word; the score is the number beside it, as on the
        // trace's own page.
        <>
          <TraceVerdictBadge trace={trace} />
          <JudgedScore run={trace} className="text-body-2-medium" />
          {trace.status === 'incomplete' && <TraceStatusBadge status={trace.status} />}
          {/* On one line: a type longer than the card is cut with an ellipsis, never run past its edge. */}
          {!trace.has_verdict && trace.error_type && (
            <NoVerdictType trace={trace} className="min-w-0 truncate" />
          )}
        </>
      }
      durationMs={trace.duration_ms}
      when={trace.finished_at ?? trace.started_at}
    />
  );
}
