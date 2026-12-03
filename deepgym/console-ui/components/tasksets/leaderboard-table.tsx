'use client';

import { DataTable } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { TableLoadError } from '@/components/ui/not-loaded';
import { TextLink } from '@/components/ui/text-link';
import type { Leaderboard, LeaderboardRow } from '@/lib/types';
import { type BoardRow, shownColumns } from './leaderboard-columns';

/**
 * The API's ranked rows as table rows, each with its per-environment rows. Only a model takes a
 * rank: the reference and a pasted solution are not in the race. Models with the same mean score
 * share a rank, and one with nothing judged has none.
 */
function boardRows(board: Leaderboard): BoardRow[] {
  const modelMean = (row: LeaderboardRow) => (row.solver.kind === 'model' ? row.totals.mean_score : null);
  const means = board.rows.flatMap((row) => modelMean(row) ?? []);
  // One more than the models that score higher, so equal scores share a rank.
  const rank = (mean: number | null) =>
    mean === null ? null : means.filter((other) => other > mean).length + 1;
  return board.rows.map((row) => ({
    id: row.solver.id,
    kind: 'solver',
    rank: rank(modelMean(row)),
    solver: row.solver,
    totals: row.totals,
    covered: row.environments_covered,
    of: row.environments.length,
    environments: row.environments.map((env) => ({
      id: `${row.solver.id}/${env.environment}`,
      kind: 'environment',
      environment: env.environment,
      totals: env.totals,
    })),
  }));
}

/**
 * Models (and the reference and pasted solutions) ranked by mean score; Enter or click shows a
 * row's environments. Rates and means are over judged attempts, so a solver with nothing judged
 * shows dashes; its attempts without a verdict are a count of their own. `board` is undefined
 * while it loads, and when it did not: `error` then says why.
 */
export function LeaderboardTable({ board, error }: { board: Leaderboard | undefined; error?: string }) {
  return (
    <DataTable
      label="Leaderboard"
      data={board ? boardRows(board) : []}
      columns={shownColumns(board)}
      getSubRows={(row) => (row.kind === 'solver' ? row.environments : undefined)}
      empty={
        board ? (
          <EmptyState title="No attempts yet">
            <span>
              Trace episodes of these environments with{' '}
              <code className="font-mono text-text-primary">
                dg.trace(env, AgentMeta(name=..., model=...))
              </code>
              , or run a reference or pasted solution from <TextLink href="/runs/">Runs</TextLink>.
            </span>
          </EmptyState>
        ) : error ? (
          <TableLoadError what="the leaderboard" error={error} />
        ) : (
          <Loading label="Loading leaderboard" />
        )
      }
    />
  );
}
