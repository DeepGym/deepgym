/** What the trace list can be asked for: its filters, orders, groupings and views, as the URL names them. */

import type { TraceStatus } from '@/lib/types';
import { oneOf, useQueryParam } from '@/lib/use-query-param';

/** The list filters, as named in the URL and the API; each can repeat. */
export const FILTER_NAMES = ['verdict', 'status', 'environment', 'agent', 'model'] as const;

export type Filters = Record<string, string[]>;

/** The verdict filter's choices, and the headings of a list grouped by verdict. */
export const VERDICTS = { all: 'All', pass: 'Passed', fail: 'Failed', no_verdict: 'No verdict' } as const;
/** The verdict choice that filters nothing. */
export const ALL_VERDICTS = 'all' satisfies keyof typeof VERDICTS;
export const STATUSES: readonly TraceStatus[] = ['complete', 'incomplete'];
/** The filters with a fixed set of values; the others take any name. */
const FIXED: Record<string, readonly string[]> = {
  verdict: Object.keys(VERDICTS).filter((key) => key !== ALL_VERDICTS),
  status: STATUSES,
};

/** `filters` without the values a link should not hold: the API refuses the whole list for one. */
export const accepted = (filters: Filters): Filters =>
  Object.fromEntries(
    Object.entries(filters).map(([name, values]) => [
      name,
      values.filter((value) => FIXED[name]?.includes(value) ?? true),
    ]),
  );

export const VIEWS = { grid: 'Grid', list: 'List' } as const;
export const SORTS = {
  newest: 'Newest first',
  oldest: 'Oldest first',
  'score-high': 'Score, high to low',
  'score-low': 'Score, low to high',
  steps: 'Most steps',
  longest: 'Longest',
} as const;
export const GROUPS = {
  none: 'No grouping',
  environment: 'Group by environment',
  model: 'Group by model',
  agent: 'Group by agent',
  verdict: 'Group by verdict',
} as const;

export type View = keyof typeof VIEWS;
export type Sort = keyof typeof SORTS;
export type Group = keyof typeof GROUPS;

/** Whether `key` is one of the choices `labels` names. */
export const isChoice = <T extends string>(labels: Record<T, string>, key: string | null): key is T =>
  key !== null && Object.hasOwn(labels, key);

/** The choices `labels` names, as a control's options. */
export const optionsOf = <T extends string>(labels: Record<T, string>) =>
  (Object.keys(labels) as T[]).map((value) => ({ value, label: labels[value] }));

/**
 * One choice kept in the URL under `name`, so back, forward, refresh and a shared link keep it.
 * The first of `labels` is the default: it stays out of the URL, and a value the URL should not
 * hold reads as it.
 */
function useChoice<T extends string>(name: string, labels: Record<T, string>) {
  const [raw, setRaw] = useQueryParam(name);
  const known = Object.keys(labels) as T[];
  const set = (next: T) => setRaw(next === known[0] ? null : next);
  return [oneOf(known, raw), set] as const;
}

export const useView = () => useChoice<View>('view', VIEWS);
export const useSort = () => useChoice<Sort>('sort', SORTS);
export const useGroup = () => useChoice<Group>('group', GROUPS);
