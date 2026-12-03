import type { ColumnDef } from '@tanstack/react-table';
import { NAME_CELL } from './data-table';

/**
 * The environment column of a table of runs: it takes the spare room, and a name that does not
 * fit is cut, whole in its tooltip.
 */
export const environmentColumn = <T extends { environment: string }>(): ColumnDef<T> => ({
  id: 'environment',
  accessorKey: 'environment',
  header: 'Environment',
  cell: ({ row }) => <span title={row.original.environment}>{row.original.environment}</span>,
  meta: { className: `${NAME_CELL} font-mono text-body-2-medium text-text-primary` },
});

/**
 * The name column of a table that has a Details column of long text. With room the details have
 * the spare width, so the name keeps to its own. A table too narrow for the Details column
 * (`hideBelow: '40rem'` on it) is left with the name and the verdict: there the name takes the
 * room, as `NAME_CELL` does, and says the details under it, whole and wrapped.
 */
export function nameWithDetails<T extends { name: string }>(
  header: string,
  details: (row: T) => string,
): ColumnDef<T> {
  return {
    id: 'name',
    accessorFn: (row) => row.name,
    header,
    cell: ({ row }) => (
      <>
        <span title={row.original.name}>{row.original.name}</span>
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
