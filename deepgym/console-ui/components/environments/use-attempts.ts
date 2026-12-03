'use client';

import { useMemo } from 'react';
import { useApi } from '@/lib/api';
import type { EnvironmentSummary, RunPage, TraceFilePage } from '@/lib/types';
import { type Attempt, attemptsByEnvironment, tracesQuery } from './evidence';

interface AttemptsState {
  /** Each environment's attempts, newest first; undefined until every list has loaded. */
  attempts: Map<string, Attempt[]> | undefined;
  /** Why the traces or runs could not be loaded. */
  error: string | undefined;
  /** Trace files that could not be read, so count for nothing. */
  unreadable: number;
}

/**
 * Every trace and finished run of the registry's environments, or of `only` one environment: one
 * of the registry's, or a gym outside it that the server loads by its folder, which then has
 * attempts of its own. Nothing is fetched while `only` is null (the page does not know yet which
 * environment it shows). The registry list is needed either way: a folder two environments share
 * counts for neither.
 */
export function useAttempts(envs: EnvironmentSummary[] | undefined, only?: string | null): AttemptsState {
  const traces = useApi<TraceFilePage>(
    only === null ? null : `/trace-files${only ? `?${tracesQuery(only)}` : ''}`,
  );
  // Every run: one may name its environment by folder, which the server's filter would miss.
  const runs = useApi<RunPage>(only === null ? null : '/runs');
  const attempts = useMemo(() => {
    if (!envs || !traces.data || !runs.data) return undefined;
    const ids = envs.map((env) => env.id);
    return attemptsByEnvironment(
      only && !ids.includes(only) ? [...ids, only] : ids,
      traces.data.traces,
      runs.data.runs,
    );
  }, [envs, only, traces.data, runs.data]);
  return { attempts, error: traces.error ?? runs.error, unreadable: traces.data?.unreadable ?? 0 };
}
