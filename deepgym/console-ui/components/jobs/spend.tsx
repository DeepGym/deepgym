import type { ColumnDef } from '@tanstack/react-table';
import { formatTokens, totalTokens } from '@/lib/format';
import { spendText } from '@/lib/job-stats';
import type { Spend, Usage } from '@/lib/types';

/** What the dash of a missing amount stands for. It is never a zero. */
const NOT_RECORDED = 'not recorded';

/** Whether a formatted amount is the dash of one nobody recorded. */
const isMissing = (amount: string): boolean => amount === '-';

/**
 * A token count, a cost or a step count: the dash of a missing one says "not recorded", and is never
 * a zero. A screen reader gets the words in place of the dash.
 */
export function Amount({ children }: { children: string }) {
  if (!isMissing(children)) return children;
  return (
    <span title={NOT_RECORDED}>
      <span aria-hidden>-</span>
      <span className="sr-only">{NOT_RECORDED}</span>
    </span>
  );
}

/** An amount as a headline `Stat`: the dash of a missing one says "not recorded" beside it. */
export const headlineAmount = (value: string) => ({
  value,
  hint: isMissing(value) ? NOT_RECORDED : undefined,
});

/** How a column of figures sits in the usage tables: at the end, in tabular figures, on one line. */
export const NUMBER = {
  align: 'end',
  className: 'whitespace-nowrap text-text-secondary tabular-nums',
} as const;

/** A usage's token categories, in the order they are listed. Reasoning is part of output, not one of its own. */
const TOKEN_CATEGORIES = [
  ['Input', 'input_tokens'],
  ['Output', 'output_tokens'],
  ['Cache read', 'cache_read_tokens'],
  ['Cache write', 'cache_write_tokens'],
] as const satisfies readonly (readonly [string, keyof Usage])[];

/**
 * A column of tokens per category, for rows that carry usage. In every usage column a figure nobody
 * recorded sorts last whichever way, never as the least.
 */
export const categoryColumns = <T extends Spend>(): ColumnDef<T>[] =>
  TOKEN_CATEGORIES.map(([header, key]) => ({
    id: key,
    header,
    accessorFn: (row) => row.usage?.[key] ?? undefined,
    sortUndefined: 'last',
    cell: ({ row }) => <Amount>{formatTokens(row.original.usage?.[key])}</Amount>,
    // A narrow table keeps the totals: the categories come back with room.
    meta: { ...NUMBER, hideBelow: '56rem' },
  }));

/**
 * The columns for all tokens and for the cost. A lower bound says "at least", or the shorter
 * `bound` of a table with less room ("≥ ").
 */
export const totalColumns = <T extends Spend>(bound?: string): ColumnDef<T>[] => [
  {
    id: 'tokens',
    header: 'Tokens',
    accessorFn: (row) => totalTokens(row.usage) ?? undefined,
    sortUndefined: 'last',
    cell: ({ row }) => <Amount>{spendText(row.original, bound).tokens}</Amount>,
    meta: NUMBER,
  },
  {
    id: 'cost',
    header: 'Cost',
    accessorFn: (row) => row.cost_usd ?? undefined,
    sortUndefined: 'last',
    cell: ({ row }) => <Amount>{spendText(row.original, bound).cost}</Amount>,
    meta: NUMBER,
  },
];
