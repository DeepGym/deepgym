'use client';

import { useRouter } from 'next/navigation';
import { useRef } from 'react';
import { Button } from '@/components/affect/button-clean';
import { EmptyState } from '@/components/ui/empty-state';
import { Loading } from '@/components/ui/loading';
import { Notice } from '@/components/ui/notice';
import { PageHeader } from '@/components/ui/page-header';
import { TextLink } from '@/components/ui/text-link';
import { useApi } from '@/lib/api';
import type { CompareReport } from '@/lib/types';
import { usePhone } from '@/lib/use-phone';
import { oneOf, useQueryParam } from '@/lib/use-query-param';
import { cx } from '@/utils/cx';
import { compareFailure, compareHref, TASK_FILTERS } from './compare';
import { ComparePicker } from './compare-picker';
import { CompareSummary } from './compare-summary';
import { TaskChecks } from './task-checks';
import { TaskTable } from './task-table';

/** An eval's id, linking to its runs. */
function EvalLink({ id }: { id: string }) {
  return (
    <TextLink href={`/runs/?group=${encodeURIComponent(id)}`} className="font-mono">
      {id}
    </TextLink>
  );
}

/**
 * The task whose checks are open (?task=), and how opening and closing one move through the
 * history, given the table's filter (`show`). The first task to open is a new page in the history,
 * so Back returns to the table; another task edits that page.
 */
function useOpenTask(show: string | null) {
  const router = useRouter();
  const [open, setOpen] = useQueryParam('task');
  // The filter the table had when this page added the open task's page to the history; undefined
  // while it has added none.
  const pushed = useRef<string | null | undefined>(undefined);
  // Closing goes back over that page, so no second copy of the table is left behind for Back to
  // step through. Back leads to the table as it was, though: with another filter picked since,
  // that would undo the pick, so the address is edited instead and keeps it. A task opened by its
  // address has no such page either way.
  const closeTask = () => {
    const filterThen = pushed.current;
    pushed.current = undefined;
    if (filterThen === undefined || filterThen !== show) return setOpen(null);
    router.back();
  };
  const openTask = (next: string | null) => {
    if (next === null) return closeTask();
    if (open !== null) return setOpen(next);
    pushed.current = show;
    setOpen(next, 'push');
  };
  return { open, openTask, closeTask };
}

/**
 * Eval B against eval A (?a=&b=), task by task: the flip counts, pass@1 and the paired test,
 * every task behind a filter (?show=), and one task's checks (?task=) beside them, or in their
 * place where the page is too narrow for both.
 */
export function ComparePage() {
  const router = useRouter();
  const [a] = useQueryParam('a');
  const [b] = useQueryParam('b');
  const [show, setShow] = useQueryParam('show');
  const { open, openTask, closeTask } = useOpenTask(show);

  const pair = a && b && a !== b ? { a, b } : null;
  const {
    data: report,
    error,
    reload,
  } = useApi<CompareReport>(pair ? `/runs/compare?${new URLSearchParams(pair)}` : null);
  const failure = pair && error ? compareFailure(error, pair) : null;
  const task = report?.tasks.find((item) => item.key === open);

  const compare = (nextA: string, nextB: string) => {
    // The same pair again asks the server again; another pair is a new page in the history.
    if (nextA === a && nextB === b) void reload();
    else router.push(compareHref(nextA, nextB));
  };
  // A page under another keeps its actions in its own header, where a phone has no room beside
  // the breadcrumb: there the two fields are the first row of the page, from its leading edge.
  const phone = usePhone();
  const picker = <ComparePicker key={`${a} ${b}`} a={a} b={b} onCompare={compare} />;

  return (
    <>
      <PageHeader
        breadcrumb={[{ label: 'Runs', href: '/runs/' }]}
        title="Compare"
        description="A candidate eval, B, against a baseline eval, A, task by task."
        actions={!phone && picker}
      />
      {phone && <div className="mb-3">{picker}</div>}
      {pair ? (
        // In the page, not in the top bar, whose one line is cut when it does not fit and is hidden
        // on a narrow screen: which eval is which, and which way every delta points, is always shown.
        <p className="mb-3 text-body-2-regular text-text-secondary">
          Candidate B <EvalLink id={pair.b} /> against baseline A <EvalLink id={pair.a} />. Every delta is B
          minus A.
        </p>
      ) : a && b ? (
        <EmptyState title="A and B are the same eval">Pick two different evals to compare.</EmptyState>
      ) : (
        <EmptyState title="Nothing to compare yet">
          Enter the baseline's id in A and the candidate's in B. A run's page shows its eval id.
        </EmptyState>
      )}
      {failure && (
        <div className="mb-3 flex items-center gap-2">
          <Notice tone={failure.kind === 'running' ? 'warning' : 'error'} className="min-w-0 flex-1">
            {failure.text}
          </Notice>
          {(failure.kind === 'running' || failure.kind === 'other') && (
            <Button variant="secondary" onClick={() => void reload()}>
              Retry
            </Button>
          )}
        </div>
      )}
      {pair && !report && !error && <Loading label={`Comparing eval ${pair.b} against ${pair.a}`} />}
      {pair && report && (
        <>
          <CompareSummary report={report} />
          {/* An address that names a task neither eval ran: said, not passed over for the plain table. */}
          {open !== null && !task && (
            <div className="mt-4">
              <Notice tone="warning">This comparison has no task named {open}.</Notice>
            </div>
          )}
          {/* Split by the room the page has, not by the window: the table needs 49rem and the checks 22rem. */}
          <div className="@container mt-4">
            <div
              className={cx('grid items-start gap-3', task && '@min-[72rem]:grid-cols-[minmax(0,1fr)_22rem]')}
            >
              {/* Too narrow for both: the checks take the table's place, and Back or their Close leads back. */}
              <div className={cx('min-w-0', task && '@max-[72rem]:hidden')}>
                <TaskTable
                  tasks={report.tasks}
                  filter={oneOf(TASK_FILTERS, show)}
                  onFilter={(next) => setShow(next === 'all' ? null : next)}
                  open={task?.key ?? null}
                  onOpen={openTask}
                />
              </div>
              {task && <TaskChecks key={task.key} task={task} a={pair.a} b={pair.b} onClose={closeTask} />}
            </div>
          </div>
        </>
      )}
    </>
  );
}
