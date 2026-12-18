import type { TraceRow } from '@/lib/types';
import { type Group, type Sort, VERDICTS } from './trace-list-options';
import { agentName } from './trace-name';

/** Order by a number; traces without one keep their order after the rest. */
const by = (value: (trace: TraceRow) => number | null, sign: 1 | -1) => (a: TraceRow, b: TraceRow) => {
  const [x, y] = [value(a), value(b)];
  if (x === null || y === null) return Number(x === null) - Number(y === null);
  return sign * (x - y);
};

/** Each order, applied to the server's newest-first list. */
const ORDER: Record<Sort, (traces: TraceRow[]) => TraceRow[]> = {
  newest: (traces) => traces,
  oldest: (traces) => traces.toReversed(),
  'score-high': (traces) => traces.toSorted(by((trace) => trace.score, -1)),
  'score-low': (traces) => traces.toSorted(by((trace) => trace.score, 1)),
  steps: (traces) => traces.toSorted(by((trace) => trace.steps, -1)),
  longest: (traces) => traces.toSorted(by((trace) => trace.duration_ms, -1)),
};

/** The heading a trace falls under in each grouping. An empty name is no name, as on a card. */
const GROUP_OF: Record<Exclude<Group, 'none'>, (trace: TraceRow) => string> = {
  environment: (trace) => trace.environment || 'Unnamed environment',
  model: (trace) => trace.model || 'No model recorded',
  // In words, so an agent recorded by its class and by its kind is one heading.
  agent: (trace) => agentName(trace.agent),
  // The API lists only judged traces, so each passed or failed.
  verdict: (trace) => (trace.verdict === 'pass' ? VERDICTS.pass : VERDICTS.fail),
};
const VERDICT_ORDER: string[] = [VERDICTS.pass, VERDICTS.fail];

/** A run of traces, under a heading when the list is split. */
interface Section {
  label?: string;
  traces: TraceRow[];
}

/**
 * Traces under their group's heading. Verdicts keep one order and names sort, so a poll never
 * reshuffles the page.
 */
function grouped(traces: TraceRow[], group: Exclude<Group, 'none'>): Section[] {
  const groups = Map.groupBy(traces, GROUP_OF[group]);
  const labels =
    group === 'verdict' ? VERDICT_ORDER : [...groups.keys()].toSorted((a, b) => a.localeCompare(b));
  return labels.flatMap((label) => {
    const members = groups.get(label);
    return members ? [{ label, traces: members }] : [];
  });
}

/** The traces in the chosen order, under headings when grouped. */
export function sections(traces: TraceRow[], sort: Sort, group: Group): Section[] {
  const ordered = ORDER[sort](traces);
  return group === 'none' ? [{ traces: ordered }] : grouped(ordered, group);
}
