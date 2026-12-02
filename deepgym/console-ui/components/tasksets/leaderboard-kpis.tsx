import { Stat } from '@/components/ui/stat';
import { formatPercent, formatScore } from '@/lib/format';
import { passAtK } from '@/lib/stats';
import type { Leaderboard, LeaderboardRow } from '@/lib/types';

interface Best {
  row: LeaderboardRow;
  value: number;
}

/** The model row with the highest `pick`, or null when no model has one. */
function bestModel(
  rows: LeaderboardRow[],
  pick: (row: LeaderboardRow) => number | null | undefined,
): Best | null {
  let best: Best | null = null;
  for (const row of rows) {
    const value = pick(row);
    if (row.solver.kind === 'model' && value != null && (best === null || value > best.value))
      best = { row, value };
  }
  return best;
}

const modelName = (best: Best | null) =>
  best ? (best.row.solver.model ?? best.row.solver.agent ?? '') : 'no model judged';

const passAt = (k: number) => (row: LeaderboardRow) => passAtK(row.totals, k)?.value;

/** Headline numbers of a leaderboard: the best model by mean score, pass@1 and pass@10, then every attempt. */
export function LeaderboardKpis({ board }: { board: Leaderboard | undefined }) {
  const rows = board?.rows ?? [];
  const mean = bestModel(rows, (row) => row.totals.mean_score);
  const first = bestModel(rows, passAt(1));
  const tenth = bestModel(rows, passAt(10));
  const sum = (pick: (row: LeaderboardRow) => number) => rows.reduce((total, row) => total + pick(row), 0);
  const attempts = sum((row) => row.totals.attempts);
  const traced = sum((row) => (row.solver.kind === 'model' ? row.totals.attempts : 0));
  const noVerdict = sum((row) => row.totals.no_verdict);
  const value = (text: string) => (board ? text : '-');

  return (
    <div className="mb-4 grid grid-cols-2 gap-4 md:grid-cols-[repeat(auto-fit,minmax(9rem,1fr))]">
      <Stat label="Best mean score" value={value(formatScore(mean?.value))} hint={modelName(mean)} />
      <Stat label="Best pass@1" value={value(formatPercent(first?.value ?? null))} hint={modelName(first)} />
      <Stat
        label="Best pass@10"
        value={value(formatPercent(tenth?.value ?? null))}
        hint={tenth ? modelName(tenth) : 'needs 10 judged attempts at an environment'}
      />
      <Stat
        label="Attempts"
        value={value(String(attempts))}
        hint={`${traced} traced, ${attempts - traced} console runs`}
      />
      <Stat
        label="No verdict"
        value={value(String(noVerdict))}
        hint={attempts ? `${formatPercent(noVerdict / attempts)} of attempts, never scored` : 'never scored'}
      />
    </div>
  );
}
