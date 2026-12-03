'use client';

import { RiArrowDownSLine } from '@remixicon/react';
import {
  type Column,
  type ColumnDef,
  type ExpandedState,
  flexRender,
  getCoreRowModel,
  getExpandedRowModel,
  getPaginationRowModel,
  getSortedRowModel,
  type RowData,
  type SortingState,
  useReactTable,
} from '@tanstack/react-table';
import { type ReactNode, type SyntheticEvent, useState } from 'react';
import { Pagination } from '@/components/affect/pagination-clean';
import {
  Table,
  TableBody,
  TableCell,
  TableColumn,
  TableHeader,
  TableRow,
} from '@/components/base/table/table';
import { cx } from '@/utils/cx';

/** A column leaves a table that has less room than its key. Written in full so both get built. */
const HIDE_BELOW = { '40rem': '@max-[40rem]:hidden', '56rem': '@max-[56rem]:hidden' } as const;
/** The card's 16px end inset, for the cell that ends a row once the columns after it are left out. */
const ENDS_ROW_BELOW = { '40rem': '@max-[40rem]:pe-4', '56rem': '@max-[56rem]:pe-4' } as const;

type HideBelow = keyof typeof HIDE_BELOW;

declare module '@tanstack/react-table' {
  interface ColumnMeta<TData extends RowData, TValue> {
    align?: 'start' | 'end';
    /** Classes for this column's cells (width, font). */
    className?: string;
    /**
     * Leave this column out where the table itself is narrower than this, so a phone keeps the
     * name and the verdict in view instead of scrolling sideways to them. Never set it on a
     * verdict or a no verdict count.
     */
    hideBelow?: HideBelow;
  }
}

/** The width below which every column after `index` is left out, if any: that column then ends the row. */
function endsRowBelow(hidden: (HideBelow | undefined)[], index: number): HideBelow | undefined {
  const after = hidden.slice(index + 1);
  if (!after.length || !after.every(Boolean)) return undefined;
  return after.every((width) => width === '56rem') ? '56rem' : '40rem';
}

/** By column id, the classes a column's header and cells take in a table that is short of room. */
function narrowClasses<T>(columns: Column<T>[]): Record<string, string> {
  const hidden = columns.map((column) => column.columnDef.meta?.hideBelow);
  return Object.fromEntries(
    columns.map((column, index) => {
      const ends = endsRowBelow(hidden, index);
      return [column.id, cx(hidden[index] && HIDE_BELOW[hidden[index]], ends && ENDS_ROW_BELOW[ends])];
    }),
  );
}

/**
 * Classes for the cells of a table's name column: it takes the room the other columns leave, and
 * a name that does not fit is cut with an ellipsis instead of pushing them out of view. The other
 * columns get no spare room, so each needs a least width (`min-w-*`) or text that cannot wrap. A
 * narrow table pads it, so a name wrapped to two lines (`NameLine`) keeps clear of the row's borders.
 */
export const NAME_CELL = 'w-full max-w-0 truncate @max-[40rem]:py-1.5';

/** Keep an event inside the control it happened in. */
const contain = (event: SyntheticEvent) => event.stopPropagation();

/**
 * A control inside a row that has an action, such as a button that copies an id: pressing it does
 * not also run the row's action. The row listens for every press inside it, so without this a tap
 * on the control's icon, a screen reader's click or Enter on the control would open the row too.
 */
export function RowControl({ children, className }: { children: ReactNode; className?: string }) {
  return (
    // biome-ignore lint/a11y/noStaticElementInteractions: not a control itself, it keeps the events of the one inside.
    <span
      className={cx('inline-flex', className)}
      onPointerDown={contain}
      onMouseDown={contain}
      onClick={contain}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') contain(event);
      }}
    >
      {children}
    </span>
  );
}

/** Which page is shown, out of how many, and how to move to another. */
export interface Paging {
  pageIndex: number;
  pageCount: number;
  onPageChange: (pageIndex: number) => void;
}

interface DataTableProps<T extends { id: string }> {
  label: string;
  data: T[];
  columns: ColumnDef<T>[];
  /** Enter or click on a row that has no sub-rows. */
  onRowAction?: (row: T) => void;
  /** The row whose detail is open beside the table: it is marked as the current one. */
  currentId?: string;
  /** Rows nested under a row, shown while it is expanded; Enter or click toggles it. */
  getSubRows?: (row: T) => T[] | undefined;
  initialSort?: SortingState;
  /** Rows per page; omit to show every row. */
  pageSize?: number;
  /**
   * Pages fetched from the server, instead of `pageSize`: `data` is the page at `pageIndex`.
   * Sorting is off, since it could only reorder that one page.
   */
  serverPaging?: Paging;
  empty?: ReactNode;
}

/**
 * A TanStack table model (sorting, paging, expanding) rendered with the React Aria table in
 * components/base: arrow keys move between rows, Enter runs the row action or toggles a row's
 * sub-rows, headers sort. Rows are 36px (app/globals.css). A table that is short of room drops
 * the columns marked `hideBelow` and cuts the name marked `NAME_CELL`.
 */
export function DataTable<T extends { id: string }>({
  label,
  data,
  columns,
  onRowAction,
  currentId,
  getSubRows,
  initialSort = [],
  pageSize,
  serverPaging,
  empty,
}: DataTableProps<T>) {
  const [sorting, setSorting] = useState<SortingState>(initialSort);
  const [expanded, setExpanded] = useState<ExpandedState>({});
  const table = useReactTable({
    data,
    columns,
    state: { sorting, expanded },
    onSortingChange: setSorting,
    onExpandedChange: setExpanded,
    enableSorting: !serverPaging,
    getRowId: (row) => row.id,
    getSubRows,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getExpandedRowModel: getExpandedRowModel(),
    ...(pageSize
      ? { getPaginationRowModel: getPaginationRowModel(), initialState: { pagination: { pageSize } } }
      : {}),
    autoResetPageIndex: true,
  });
  const sort = sorting[0];
  // Only a table that was asked for pages has them: the model counts ten rows to a page on its own.
  const paging: Paging | undefined =
    serverPaging ??
    (pageSize
      ? {
          pageIndex: table.getState().pagination.pageIndex,
          pageCount: table.getPageCount(),
          onPageChange: (pageIndex) => table.setPageIndex(pageIndex),
        }
      : undefined);
  const narrow = narrowClasses(table.getAllLeafColumns());

  return (
    // The container the `hideBelow` columns measure: the table's own width, not the window's. It
    // has a name for the parts that measure a table and no other box they may be in, as the cap on
    // a verdict's reason does (`VerdictBadge`).
    <div className="@container/table">
      <Table
        aria-label={label}
        sortDescriptor={
          sort ? { column: sort.id, direction: sort.desc ? 'descending' : 'ascending' } : undefined
        }
        onSortChange={(next) =>
          setSorting([{ id: String(next.column), desc: next.direction === 'descending' }])
        }
        onRowAction={
          onRowAction || getSubRows
            ? (key) => {
                const row = table.getRow(String(key));
                if (row.getCanExpand()) row.toggleExpanded();
                else onRowAction?.(row.original);
              }
            : undefined
        }
      >
        <TableHeader>
          {table.getFlatHeaders().map((header) => {
            const align = header.column.columnDef.meta?.align;
            return (
              <TableColumn
                key={header.id}
                id={header.id}
                isRowHeader={header.index === 0}
                allowsSorting={header.column.getCanSort()}
                className={cx('group', align === 'end' && 'text-end', narrow[header.column.id])}
              >
                {({ allowsSorting, sortDirection }) => (
                  // A block flex row, so end-aligned headers sit on the same line as the others.
                  <span className={cx('flex items-center gap-0.5', align === 'end' && 'flex-row-reverse')}>
                    {flexRender(header.column.columnDef.header, header.getContext())}
                    {allowsSorting && (
                      <RiArrowDownSLine
                        aria-hidden
                        className={cx(
                          'size-3.5 text-foreground-icon-tertiary transition-[transform,opacity]',
                          !sortDirection && 'opacity-0 group-hover:opacity-70',
                          sortDirection === 'ascending' && 'rotate-180',
                        )}
                      />
                    )}
                  </span>
                )}
              </TableColumn>
            );
          })}
        </TableHeader>
        <TableBody items={table.getRowModel().rows} renderEmptyState={() => empty}>
          {(row) => (
            <TableRow
              id={row.id}
              // Styled in app/globals.css, with the row hover it has to win over. The table part
              // passes data attributes only, so the page's heading is what names the open row.
              data-current={row.id === currentId || undefined}
            >
              {row.getVisibleCells().map((cell) => {
                const { align, className } = cell.column.columnDef.meta ?? {};
                return (
                  <TableCell
                    key={cell.id}
                    className={cx(align === 'end' && 'text-end', className, narrow[cell.column.id])}
                  >
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </TableCell>
                );
              })}
            </TableRow>
          )}
        </TableBody>
      </Table>
      {paging && paging.pageCount > 1 && (
        <div className="border-t border-separator-border px-4 py-2">
          <Pagination
            aria-label={`${label} pages`}
            page={paging.pageIndex + 1}
            pageCount={paging.pageCount}
            onPageChange={(page) => paging.onPageChange(page - 1)}
          />
        </div>
      )}
    </div>
  );
}
