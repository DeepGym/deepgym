import { Stat } from '@/components/ui/stat';
import { VerdictSwatch } from '@/components/ui/verdict-bar';
import { formatCount, formatPercent, formatScore, plural } from '@/lib/format';
import { type Better, type DeltaUnit, delta, judgedPassRate, noVerdictShare } from '@/lib/stats';
import type { RunTotals } from '@/lib/types';

/** One headline figure of some run totals, with what a card needs to show it. */
export interface RunFact {
  label: string;
  value: (totals: RunTotals) => number | null;
  format: (value: number | null) => string;
  unit: DeltaUnit;
  /** No verdict has no better direction: it is never good or bad, only counted. */
  better: Better;
  /** What the figure is over, on the line under it. */
  note: (totals: RunTotals) => string;
  /** True for the count of runs without a verdict: above zero it carries the no verdict mark. */
  marked?: boolean;
}

/** Under a count of no runs without a verdict: every finished run was judged, be that none, one or more. */
const allJudged = (finished: number): string => {
  if (finished === 0) return 'no solution run finished';
  return finished === 1
    ? 'the finished solution run was judged'
    : `all ${finished} finished solution runs were judged`;
};

/**
 * The pass rate and the mean score are of the judged runs only. A run with no verdict has neither,
 * so it is counted in a card of its own, never folded in as a failure or a score of 0. Overview and
 * Runs show these three the same way. The totals are of solution runs only, the reference's and
 * pasted ones (`/runs/stats`): a model's run is a trace and is in none of them, so each note says so.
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
  {
    label: 'No verdict',
    value: (totals) => totals.no_verdict_count,
    format: (value) => String(value ?? 0),
    unit: 'count',
    better: 'neither',
    note: (totals) =>
      totals.no_verdict_count
        ? `${formatPercent(noVerdictShare(totals))} of ${plural(totals.finished, 'finished solution run')}`
        : allJudged(totals.finished),
    marked: true,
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
      mark={fact.marked && value ? <VerdictSwatch tone="none" /> : undefined}
      delta={change}
      hint={change && range ? `vs prev ${range}` : undefined}
      note={fact.note(current)}
    />
  );
}
