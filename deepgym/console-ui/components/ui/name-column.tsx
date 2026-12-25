import type { ColumnDef } from '@tanstack/react-table';
import { Fragment, type ReactNode } from 'react';
import { HIDDEN_ALREADY, hiddenOnPage } from '@/lib/account';
import { cx } from '@/utils/cx';
import { NAME_CELL } from './data-table';

/**
 * A word of a name with the separators that end it: `web_`, `shell-`, `cyber/`. A dot ends none,
 * so a version such as 4.1 stays in one piece.
 */
const WORD = /[^_\-/]+[_\-/]*|[_\-/]+/g;

/**
 * A line of a name cell. With room it is cut to one line, whole in its tooltip. A table from 20rem
 * to 40rem wide wraps it instead and shows it whole: a phone has no hover to read a tooltip, and
 * two names that start the same would read the same there. Wrapped, it breaks between the words
 * of the name before it breaks inside one; what the line says stays the same. The lower bound is
 * the leaderboard's, whose line has room for a few letters in a table narrower than 20rem, too
 * little to wrap a name in. Every line follows it: below it a line stays on one line, so a
 * leaderboard's rows that start the same read the same there, and a column as wide as its name,
 * as in the Task sets list, grows with it.
 */
export function NameLine({ text, className }: { text: string; className?: string }) {
  // Hidden before it is split into words, which the page filter would read one at a time; the
  // mark keeps it from hiding a word again that the split made (`team_` then `ann/`).
  const shown = hiddenOnPage(text);
  return (
    <span
      {...HIDDEN_ALREADY}
      title={text}
      className={cx(
        'truncate @min-[20rem]:@max-[40rem]:wrap-anywhere @min-[20rem]:@max-[40rem]:whitespace-normal',
        className,
      )}
    >
      {(shown.match(WORD) ?? [shown]).map((word, index) => (
        <Fragment key={index}>
          {/* A browser breaks at a `wbr` even on a line that is cut, so only a line that wraps has one. */}
          {index > 0 && <wbr className="hidden @min-[20rem]:@max-[40rem]:inline" />}
          {word}
        </Fragment>
      ))}
    </span>
  );
}

/**
 * The environment column of a table of runs: it takes the spare room, and its name is a `NameLine`.
 */
export const environmentColumn = <T extends { environment: string }>(): ColumnDef<T> => ({
  id: 'environment',
  accessorKey: 'environment',
  header: 'Environment',
  cell: ({ row }) => <NameLine text={row.original.environment} className="block" />,
  meta: { className: `${NAME_CELL} font-mono text-body-2-medium text-text-primary` },
});

/**
 * The name column of a table that has a Details column of long text. With room the details have
 * the spare width, so the name keeps to its own. A table too narrow for the Details column
 * (`hideBelow: '40rem'` on it) is left with the name and the verdict: there the name takes the
 * room, as `NAME_CELL` does, and says the details under it, whole and wrapped. The name is a
 * `NameLine` unless `name` draws it.
 */
export function nameWithDetails<T extends { name: string }>(
  header: string,
  details: (row: T) => ReactNode,
  name: (row: T) => ReactNode = (row) => <NameLine text={row.name} className="block" />,
): ColumnDef<T> {
  return {
    id: 'name',
    accessorFn: (row) => row.name,
    header,
    cell: ({ row }) => (
      <>
        {name(row.original)}
        <span className="hidden font-sans wrap-anywhere whitespace-pre-wrap text-text-secondary @max-[40rem]:block">
          {details(row.original)}
        </span>
      </>
    ),
    meta: {
      className:
        'max-w-64 truncate font-mono text-text-primary @max-[40rem]:w-full @max-[40rem]:max-w-0 @max-[40rem]:py-1.5',
    },
  };
}

/**
 * The cells of the Details column beside `nameWithDetails`, where the details are prose. Wide enough
 * to read, so the text does not wrap to a word a line, and as wide as the table allows. A path or a
 * URL has no space to wrap at: it breaks where the line ends, so it never widens the table.
 */
export const DETAILS_CELL = {
  className: 'w-full min-w-64 wrap-anywhere whitespace-pre-wrap text-text-secondary',
  hideBelow: '40rem',
} as const;

/**
 * The same column where the details are one line, cut where the cell ends: the text never widens the
 * table, and a line needs less room to read than prose that wraps.
 */
export const LINE_CELL = {
  ...DETAILS_CELL,
  className: 'w-full max-w-0 min-w-40 text-text-secondary',
} as const;
