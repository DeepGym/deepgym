'use client';

import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis } from 'recharts';
import { Card } from '@/components/ui/card';
import { EmptyState } from '@/components/ui/empty-state';
import { ExplainedName } from '@/components/ui/explained-name';
import { Loading } from '@/components/ui/loading';
import { formatPercent } from '@/lib/format';
import { countedErrorWords, useGlossary } from '@/lib/glossary';
import type { RunStats } from '@/lib/types';

/** The edges of the ten bars that the scale names: every other one, from a score of 0 to a score of 1. */
const EDGES = [0, 0.2, 0.4, 0.6, 0.8, 1];

interface ScoreDistributionProps {
  /** Judged runs per score tenth; undefined while they load. */
  bins: number[] | undefined;
  /** What to say when no bin holds a run. */
  empty?: string;
}

/** Judged runs per score tenth (0.0-0.1 ... 0.9-1.0); a run with no verdict has no score and is in no bar. */
export function ScoreDistribution({ bins, empty = 'No judged runs in this window' }: ScoreDistributionProps) {
  const data = (bins ?? []).map((runs, index) => ({ bin: (index / 10).toFixed(1), runs }));
  if (bins && !bins.some(Boolean)) {
    return (
      <Card title="Score distribution">
        <EmptyState title={empty} />
      </Card>
    );
  }
  return (
    <Card title="Score distribution">
      {/* With its scale, as tall as the list of error types beside it. */}
      <div className="h-27">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 0, bottom: 0, left: 0 }}>
            {/* Names each bar for its tooltip; the scale under the chart is drawn by the bars' edges. */}
            <XAxis dataKey="bin" hide />
            <Tooltip
              cursor={{ fill: 'var(--color-background-secondary-hover)' }}
              contentStyle={{
                background: 'var(--color-background-primary-default)',
                border: '1px solid var(--color-border-button-default)',
                borderRadius: 8,
                fontSize: 12,
              }}
              labelFormatter={(bin) => `score ${bin} to ${(Number(bin) + 0.1).toFixed(1)}`}
            />
            <Bar dataKey="runs" fill="var(--color-chart-1)" radius={[3, 3, 0, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      {/* Each bar spans a tenth, so the scale names their edges from end to end: the last bar ends at 1.0. */}
      <div
        aria-hidden
        className="mt-1 flex justify-between text-caption-2-regular text-text-tertiary tabular-nums"
      >
        {EDGES.map((edge) => (
          <span key={edge}>{edge.toFixed(1)}</span>
        ))}
      </div>
    </Card>
  );
}

/**
 * Every error type of the window, most common first, each with its count and share of the errored
 * runs. A count mixes runs with a verdict and without, so a type's tooltip says what it means for each.
 */
export function ErrorTypes({ errorTypes }: { errorTypes: RunStats['error_types'] | undefined }) {
  const glossary = useGlossary();
  const all = errorTypes ?? [];
  const total = all.reduce((sum, item) => sum + item.count, 0);
  if (errorTypes && total === 0) {
    return (
      <Card title="Error types">
        <EmptyState title="No errors in this window" />
      </Card>
    );
  }
  return (
    <Card title="Error types">
      {!errorTypes ? (
        <Loading label="Loading error types" />
      ) : (
        // As tall as the chart beside it; a long list scrolls rather than being cut.
        <ul aria-label="Error types" className="scrollbar-thin flex max-h-32 flex-col gap-3 overflow-y-auto">
          {all.map((item) => {
            const share = item.count / total;
            return (
              <li
                key={item.error_type}
                className="grid grid-cols-[minmax(0,11rem)_minmax(0,1fr)_5.5rem] items-center gap-3"
              >
                <ExplainedName
                  name={item.error_type}
                  words={countedErrorWords(glossary, item.error_type)}
                  cut
                  className="text-caption-1-medium text-text-primary"
                />
                {/* The hatch of no verdict: a run with an error type was not judged, so it is never in the fail color. */}
                <div aria-hidden className="h-2 overflow-hidden rounded-full bg-background-tertiary-default">
                  <div className="h-full rounded-full bg-hatch" style={{ width: `${share * 100}%` }} />
                </div>
                <span className="text-end text-caption-1-medium text-text-primary tabular-nums">
                  {item.count} <span className="text-text-tertiary">{formatPercent(share)}</span>
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </Card>
  );
}
