'use client';

import type { ColumnDef } from '@tanstack/react-table';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { Checkbox } from '@/components/affect/checkbox-clean';
import { Card } from '@/components/ui/card';
import { DataTable, RowControl } from '@/components/ui/data-table';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { LoadError, TableLoadError } from '@/components/ui/not-loaded';
import { TextLink } from '@/components/ui/text-link';
import { timeAgo } from '@/lib/format';
import type { RunGroup, RunGroupPage } from '@/lib/types';
import { usePagedApi } from '@/lib/use-paged-api';
import { compareHref } from './compare';

/** A side of the comparison: every delta on the page is B, the candidate, minus A, the baseline. */
type Side = 'a' | 'b';

const SIDE_MARK: Record<Side, string> = { a: 'A, the baseline', b: 'B, the candidate' };

/** The eval ticked for each side; null for a side that has none yet. */
type Picks = Record<Side, string | null>;

/** `picks` after a press on eval `id`: its side is given up, or it takes the first side that is free. */
function toggled(picks: Picks, id: string): Picks {
  if (picks.a === id) return { ...picks, a: null };
  if (picks.b === id) return { ...picks, b: null };
  if (picks.a === null) return { ...picks, a: id };
  if (picks.b === null) return { ...picks, b: id };
  return picks;
}

/** What is ticked so far and what is still to tick, in one line. */
function chosen({ a, b }: Picks): string {
  if (a && b) return `Candidate B ${b} against baseline A ${a}.`;
  if (a) return `Baseline A is ${a}. Tick the candidate, B.`;
  if (b) return `Candidate B is ${b}. Tick the baseline, A.`;
  return 'Tick the baseline eval, A, then the candidate, B.';
}

/** An eval as a row of the list. */
interface EvalRow extends RunGroup {
  id: string;
  /** The side it is ticked for. */
  side: Side | null;
  /** Both sides are taken by other evals, so it cannot be ticked. */
  locked: boolean;
  /** Tick it, or untick it. */
  onToggle: () => void;
}

/** A table short of room keeps the tick, the eval and when it started. */
const columns: ColumnDef<EvalRow>[] = [
  {
    id: 'eval',
    header: 'Eval',
    cell: ({ row: { original: group } }) => (
      // The row takes a press too: a tick on the box must not count twice.
      <RowControl>
        <Checkbox
          checked={group.side !== null}
          disabled={group.locked}
          onChange={group.onToggle}
          label={
            <>
              <span className="font-mono text-text-primary">{group.id}</span>
              {group.side && <span className="ms-2 text-text-secondary">{SIDE_MARK[group.side]}</span>}
            </>
          }
        />
      </RowControl>
    ),
    meta: { className: 'whitespace-nowrap' },
  },
  {
    id: 'environments',
    header: 'Environments',
    cell: ({ row }) => row.original.environments.join(', '),
    // Every name, wrapped: an eval is told from another by what it ran.
    meta: {
      className: 'w-full min-w-48 wrap-anywhere whitespace-normal text-text-secondary',
      hideBelow: '40rem',
    },
  },
  {
    id: 'runs',
    header: 'Runs',
    cell: ({ row }) => row.original.run_count,
    meta: { align: 'end', className: 'tabular-nums text-text-secondary', hideBelow: '40rem' },
  },
  {
    id: 'started',
    header: 'Started',
    cell: ({ row }) => timeAgo(row.original.created_at),
    meta: { align: 'end', className: 'min-w-28 whitespace-nowrap text-text-secondary' },
  },
];

interface EvalPickerProps {
  /** The evals the address names, ticked to start with. */
  a: string | null;
  b: string | null;
}

/**
 * The evals to choose two from, newest first, a page at a time. The first one ticked is A, the
 * baseline, and the second is B, the candidate; a tick is kept while another page is shown.
 * Compare opens the pair as a new page.
 */
export function EvalPicker({ a, b }: EvalPickerProps) {
  const router = useRouter();
  const { data, error, paging } = usePagedApi<RunGroupPage>('/runs/groups', 10_000);
  // The same eval on both sides is one tick.
  const [picks, setPicks] = useState<Picks>({ a, b: b === a ? null : b });
  const full = picks.a !== null && picks.b !== null;
  const rows = (data?.groups ?? []).map((group): EvalRow => {
    const id = group.group_id;
    const side = picks.a === id ? 'a' : picks.b === id ? 'b' : null;
    const onToggle = () => setPicks((now) => toggled(now, id));
    return { ...group, id, side, locked: full && side === null, onToggle };
  });

  // With nothing to tick, while loading, empty or failed, the list's one line is all there is.
  const listed = rows.length > 0;

  return (
    <div className="flex flex-col gap-3">
      {data && <LoadError what="the evals" error={error} stale />}
      <Card flush>
        {listed && (
          <div className="flex flex-wrap items-center gap-2 p-3">
            <p role="status" className="min-w-0 flex-1 text-body-2-regular text-text-secondary">
              {chosen(picks)}
            </p>
            <Button size="sm" disabled={!full} onClick={() => router.push(compareHref(picks.a, picks.b))}>
              Compare
            </Button>
          </div>
        )}
        <DataTable
          label="Evals"
          data={rows}
          columns={columns}
          serverPaging={paging}
          onRowAction={(row) => row.onToggle()}
          empty={
            data ? (
              <EmptyState title="No evals yet">
                <span>
                  Runs started together make an eval. Start them from <TextLink href="/runs/">Runs</TextLink>.
                </span>
                <span>
                  To compare two reports of{' '}
                  <code className="font-mono text-text-primary">deepgym screen</code>, run{' '}
                  <code className="font-mono text-text-primary">deepgym compare A.jsonl B.jsonl</code> in a
                  terminal.
                </span>
              </EmptyState>
            ) : error ? (
              <TableLoadError what="evals" error={error} />
            ) : (
              <Loading label="Loading evals" />
            )
          }
        />
      </Card>
      {listed && (
        <p className="text-caption-1-regular text-text-tertiary">
          Runs started together make an eval. A job's traces are not evals; an environment's Runs tab ranks
          them.
        </p>
      )}
    </div>
  );
}
