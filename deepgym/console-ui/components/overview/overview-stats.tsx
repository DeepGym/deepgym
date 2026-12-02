import { gateVerdict } from '@/components/qa/gate';
import { MetricStrip } from '@/components/ui/metric-strip';
import { Stat } from '@/components/ui/stat';
import { VerdictSwatch } from '@/components/ui/verdict-bar';
import { formatPercent, formatScore, plural } from '@/lib/format';
import { type Better, type DeltaUnit, delta, judgedPassRate, noVerdictShare, RANGES } from '@/lib/stats';
import type { QAReport, QAStatus, RunStats, RunTotals } from '@/lib/types';
import { tally } from './tally';

/** The QA verdicts that are not a pass, as the gate card names them. */
const NOT_PASSED: Record<Exclude<QAStatus, 'pass'>, string> = {
  fail: 'fail',
  inconclusive: 'inconclusive',
  skip: 'skipped',
};

interface RunFact {
  label: string;
  value: (totals: RunTotals) => number | null;
  format: (value: number | null) => string;
  unit: DeltaUnit;
  /** No verdict has no better direction: it is never good or bad, only counted. */
  better: Better;
  note: (totals: RunTotals) => string;
  /** True for the count of runs without a verdict: above zero it carries the no verdict mark. */
  marked?: boolean;
}

/** Pass rate and mean are of the judged runs only; the runs without a verdict stand next to them. */
const RUN_FACTS: RunFact[] = [
  {
    label: 'Pass rate',
    value: judgedPassRate,
    format: formatPercent,
    unit: 'rate',
    better: 'higher',
    note: (totals) => `${totals.passed} of ${plural(totals.judged_count, 'judged run')}`,
  },
  {
    label: 'Mean score',
    value: (totals) => totals.judged_mean_score,
    format: formatScore,
    unit: 'score',
    better: 'higher',
    note: () => 'judged runs only',
  },
  {
    label: 'No verdict',
    value: (totals) => totals.no_verdict_count,
    format: (value) => String(value ?? 0),
    unit: 'count',
    better: 'neither',
    note: (totals) => {
      if (totals.no_verdict_count) {
        return `${formatPercent(noVerdictShare(totals))} of ${plural(totals.finished, 'finished run')}, not scored`;
      }
      return totals.finished === 1
        ? 'the finished run was judged'
        : `all ${totals.finished} finished runs were judged`;
    },
    marked: true,
  },
];

interface OverviewStatsProps {
  /** Run totals of the period shown. */
  stats: RunStats | undefined;
  reports: QAReport[] | undefined;
}

/**
 * The four headline facts, a card each: the QA gate across gyms, then the judged pass rate and
 * mean of the period's runs with the no verdict count next to them. A fact with nothing behind it
 * is left out, so the row never shows zeros; with no fact at all there is no row. A change is
 * shown only against a previous period that had runs.
 */
export function OverviewStats({ stats, reports = [] }: OverviewStatsProps) {
  const current = stats?.current;
  const previous = stats?.previous?.runs ? stats.previous : null;
  const range = Object.entries(RANGES).find(([, hours]) => hours === stats?.hours)?.[0];
  // Counted by the verdict each report is shown with, so the count never disagrees with the gate card.
  const verdicts = reports.map(gateVerdict);
  const others = verdicts.flatMap((verdict) => (verdict === 'pass' ? [] : [verdict]));
  const checked = verdicts.filter((verdict) => verdict !== 'skip').length;
  if (!reports.length && !current?.runs) return null;

  return (
    <MetricStrip>
      {reports.length > 0 && (
        <Stat
          label="QA gate"
          value={`${verdicts.length - others.length} of ${checked}`}
          hint="gyms pass"
          note={tally(others, NOT_PASSED) || null}
        />
      )}
      {current &&
        current.runs > 0 &&
        RUN_FACTS.map((fact) => {
          const value = fact.value(current);
          const change = previous && delta(value, fact.value(previous), fact.unit, fact.better);
          return (
            <Stat
              key={fact.label}
              label={fact.label}
              value={fact.format(value)}
              mark={fact.marked && value ? <VerdictSwatch tone="none" /> : undefined}
              delta={change}
              hint={change && range ? `vs prev ${range}` : undefined}
              note={fact.note(current)}
            />
          );
        })}
    </MetricStrip>
  );
}
