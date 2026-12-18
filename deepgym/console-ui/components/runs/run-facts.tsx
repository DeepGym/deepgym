import { Stat } from '@/components/ui/stat';
import { formatCount, formatPercent, formatScore, plural } from '@/lib/format';
import { type Better, type DeltaUnit, delta, judgedPassRate } from '@/lib/stats';
import type { RunTotals } from '@/lib/types';

/** One headline figure of some run totals, with what a card needs to show it. */
export interface RunFact {
  label: string;
  value: (totals: RunTotals) => number | null;
  format: (value: number | null) => string;
  unit: DeltaUnit;
  better: Better;
  /** What the figure is over, on the line under it. */
  note: (totals: RunTotals) => string;
}

/**
 * The pass rate and the mean score, both over the judged runs. The totals are of solution runs
 * only, the reference's and pasted ones (`/runs/stats`): a model's run is a trace and is in none of
 * them, so each note says so.
 */
export const RUN_FACTS: RunFact[] = [
  {
    label: 'Pass rate',
    value: judgedPassRate,
    format: formatPercent,
    unit: 'rate',
    better: 'higher',
    note: (totals) =>
      totals.judged_count
        ? `${formatCount(totals.passed)} of ${plural(totals.judged_count, 'judged solution run')}`
        : 'no solution run judged',
  },
  {
    label: 'Mean score',
    value: (totals) => totals.judged_mean_score,
    format: formatScore,
    unit: 'score',
    better: 'higher',
    note: (totals) => (totals.judged_count ? 'judged solution runs only' : 'no solution run judged'),
  },
];

interface RunFactStatProps {
  fact: RunFact;
  current: RunTotals;
  /** The totals of the window before, when there is one to compare with. */
  previous: RunTotals | null;
  /** The window's name, for "vs prev 7d". */
  range: string | null | undefined;
}

/** One fact as a card: its figure, its change against the window before, and what it is over. */
export function RunFactStat({ fact, current, previous, range }: RunFactStatProps) {
  const value = fact.value(current);
  const change = previous && delta(value, fact.value(previous), fact.unit, fact.better);
  return (
    <Stat
      label={fact.label}
      value={fact.format(value)}
      delta={change}
      hint={change && range ? `vs prev ${range}` : undefined}
      note={fact.note(current)}
    />
  );
}
