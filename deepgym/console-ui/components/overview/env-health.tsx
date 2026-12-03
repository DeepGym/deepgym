'use client';

import { useRouter } from 'next/navigation';
import { solutionRunsHref } from '@/components/runs/href';
import { HealthTable } from '@/components/ui/health-table';
import { worstFirst } from '@/lib/stats';
import type { EnvironmentStats } from '@/lib/types';

interface EnvHealthProps {
  /** Per-environment totals of the window; undefined while loading. */
  environments: EnvironmentStats[] | undefined;
  error?: string;
}

/** A row per environment run in the window, lowest judged pass rate first; a row opens its runs. */
export function EnvHealth({ environments, error }: EnvHealthProps) {
  const router = useRouter();
  return (
    <HealthTable
      title="Environment health"
      subject="Environment"
      rows={environments && worstFirst(environments).map((env) => ({ ...env, id: env.environment }))}
      error={error}
      empty={{ title: 'No runs in this window', hint: 'Start one with New run, or pick a longer range.' }}
      onOpen={(environment) => router.push(solutionRunsHref({ environment }))}
    />
  );
}
