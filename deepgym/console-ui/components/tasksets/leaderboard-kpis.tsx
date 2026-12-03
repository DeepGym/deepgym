import { MetricStrip } from '@/components/ui/metric-strip';
import { Stat, untilLoaded } from '@/components/ui/stat';
import { VerdictSwatch } from '@/components/ui/verdict-bar';
import { formatCount, formatPercent, formatScore, plural } from '@/lib/format';
import { passAtK } from '@/lib/stats';
import type { Leaderboard, LeaderboardRow } from '@/lib/types';
import { modelLabel } from './solver-name';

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

const modelName = (best: Best | null) => (best ? modelLabel(best.row.solver) : 'no model judged');

const passAt = (k: number) => (row: LeaderboardRow) => passAtK(row.totals, k)?.value;

/**
 * Headline numbers of a leaderboard, four cards: the best model by mean score and by pass@1, every
 * attempt, and the attempts with no verdict, which are in neither. While the board loads each number
 * is a dash with no note under it: nothing is known yet.
 */
export function LeaderboardKpis({ board }: { board: Leaderboard | undefined }) {
  // Nothing attempted yet: the table's one line says so, and four empty stats would only repeat it.
  if (board?.rows.length === 0) return null;
  const rows = board?.rows ?? [];
  const mean = bestModel(rows, (row) => row.totals.mean_score);
  const first = bestModel(rows, passAt(1));
  const sum = (pick: (row: LeaderboardRow) => number) => rows.reduce((total, row) => total + pick(row), 0);
  const attempts = sum((row) => row.totals.attempts);
  const traced = sum((row) => (row.solver.kind === 'model' ? row.totals.attempts : 0));
  const noVerdict = sum((row) => row.totals.no_verdict);
  const { value, note } = untilLoaded(board !== undefined);

  return (
    <MetricStrip>
      <Stat label="Best mean score" value={value(formatScore(mean?.value))} note={note(modelName(mean))} />
      <Stat
        label="Best pass@1"
        value={value(formatPercent(first?.value ?? null))}
        note={note(modelName(first))}
      />
      <Stat
        label="Attempts"
        value={value(String(attempts))}
        note={note(`${formatCount(traced)} traced, ${plural(attempts - traced, 'direct run')}`)}
      />
      <Stat
        label="No verdict"
        value={value(String(noVerdict))}
        mark={noVerdict > 0 ? <VerdictSwatch tone="none" /> : undefined}
        note={note(
          attempts ? `${formatPercent(noVerdict / attempts)} of attempts, never scored` : 'never scored',
        )}
      />
    </MetricStrip>
  );
}
