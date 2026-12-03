import { afterEach, expect, test } from 'bun:test';
import type { ColumnDef } from '@tanstack/react-table';
import { act } from 'react';
import { button, cleanup, render, settle } from '@/test/dom';
import { DataTable, RowControl } from './data-table';
import { VerdictBadge } from './status-badge';

afterEach(cleanup);

interface Gym {
  id: string;
  runs: number;
  score: number;
  seconds: number;
  errors: number;
}

const gyms = (count: number): Gym[] =>
  Array.from({ length: count }, (_, index) => ({
    id: `gym_${index}`,
    runs: index,
    score: 1,
    seconds: 2,
    errors: 0,
  }));

const columns: ColumnDef<Gym>[] = [
  { id: 'id', accessorKey: 'id', header: 'Environment' },
  { id: 'runs', accessorKey: 'runs', header: 'Runs', meta: { hideBelow: '40rem' } },
  { id: 'score', accessorKey: 'score', header: 'Score' },
  { id: 'seconds', accessorKey: 'seconds', header: 'Avg time', meta: { hideBelow: '56rem' } },
  { id: 'errors', accessorKey: 'errors', header: 'Errors', meta: { hideBelow: '56rem' } },
];

const shown = () => document.querySelectorAll('tbody tr').length;

/** The classes of the first row's cells that only apply in a table short of room, by column. */
const narrow = () =>
  [...document.querySelectorAll('tbody tr:first-child td')].map((cell) =>
    [...cell.classList].filter((name) => name.startsWith('@max-')).toSorted(),
  );

test('a table given no page size shows every row and no pager', async () => {
  await render(<DataTable label="Gyms" data={gyms(14)} columns={columns} />);

  expect(shown()).toBe(14);
  expect(document.querySelector('nav')).toBeNull();
});

test('a table given a page size shows one page and a pager to the rest', async () => {
  await render(<DataTable label="Gyms" data={gyms(14)} columns={columns} pageSize={10} />);

  expect(shown()).toBe(10);
  expect(document.querySelector('nav')?.getAttribute('aria-label')).toBe('Gyms pages');
});

test('the row whose detail is open is marked as the current one, and no other', async () => {
  await render(<DataTable label="Gyms" data={gyms(3)} columns={columns} currentId="gym_1" />);

  const marked = [...document.querySelectorAll('tbody tr')].map((row) => row.hasAttribute('data-current'));
  expect(marked).toEqual([false, true, false]);
});

/** A press as a mouse sends it: the events a row listens for, in a browser's order. */
function press(target: HTMLElement) {
  const pointer = { bubbles: true, button: 0, pointerId: 1, pointerType: 'mouse', pressure: 0.5 };
  target.dispatchEvent(new PointerEvent('pointerdown', pointer));
  target.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }));
  target.dispatchEvent(new PointerEvent('pointerup', { ...pointer, pressure: 0 }));
  target.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0 }));
  target.dispatchEvent(new MouseEvent('click', { bubbles: true, button: 0, detail: 1 }));
}

/** A key going down and up on `target`. */
function key(target: HTMLElement, name: string) {
  target.dispatchEvent(new KeyboardEvent('keydown', { key: name, bubbles: true }));
  target.dispatchEvent(new KeyboardEvent('keyup', { key: name, bubbles: true }));
}

test('a control in a row runs alone: no way of pressing it also runs the row action', async () => {
  const opened: string[] = [];
  const heard: string[] = [];
  const withControl: ColumnDef<Gym>[] = [
    {
      id: 'id',
      header: 'Environment',
      cell: ({ row }) => (
        <>
          <span data-name>{row.original.id}</span>
          <RowControl>
            <button type="button" onClick={() => heard.push('copy')}>
              <span data-icon>Copy</span>
            </button>
          </RowControl>
        </>
      ),
    },
  ];
  await render(
    <DataTable
      label="Gyms"
      data={gyms(1)}
      columns={withControl}
      onRowAction={(gym) => opened.push(gym.id)}
    />,
  );
  const control = button('Copy');
  const icon = document.querySelector<HTMLElement>('[data-icon]');
  const name = document.querySelector<HTMLElement>('[data-name]');
  if (!control || !icon || !name) throw new Error('no row');
  /**
   * Which ways of pressing run the row action: a click as a screen reader sends it and Enter, both
   * on `target`, and a mouse press on `under`, the element the pointer is over.
   */
  const opens = async (target: HTMLElement, under = target) => {
    const ways = {
      click: () => target.click(),
      mouse: () => press(under),
      enter: () => key(target, 'Enter'),
    };
    const ran: string[] = [];
    for (const [way, run] of Object.entries(ways)) {
      opened.length = 0;
      await act(async () => run());
      await settle();
      if (opened.length) ran.push(way);
    }
    return ran;
  };

  // The same presses next to the control still open the row.
  expect({ control: await opens(control, icon), name: await opens(name) }).toEqual({
    control: [],
    name: ['click', 'mouse', 'enter'],
  });
  // The control itself heard the click and the mouse press.
  expect(heard).toEqual(['copy', 'copy']);
});

test('a column leaves a narrow table, and the last one left takes the inset that ends a row', async () => {
  await render(<DataTable label="Gyms" data={gyms(1)} columns={columns} />);

  expect(narrow()).toEqual([
    // A column that stays follows it, so the name never ends the row.
    [],
    ['@max-[40rem]:hidden'],
    // Below 56rem the two after it are gone: the score ends the row.
    ['@max-[56rem]:pe-4'],
    ['@max-[56rem]:hidden', '@max-[56rem]:pe-4'],
    ['@max-[56rem]:hidden'],
  ]);
});

test("a verdict's reason is capped by the table it is in, cut there and never hidden", async () => {
  const verdict = { passed: null, has_verdict: false, error_type: 'policy_sandbox_failure' } as const;
  const withVerdict: ColumnDef<Gym>[] = [
    columns[0],
    { id: 'verdict', header: 'Verdict', cell: () => <VerdictBadge verdict={verdict} /> },
  ];
  await render(<DataTable label="Gyms" data={gyms(1)} columns={withVerdict} />);

  // A cell is as wide as its text, so an uncapped reason took the name's room and then the card's.
  // A test has no layout: this reads the classes that have to agree, the container a table is and
  // the caps that measure it, one on each side of the width where a table's columns come back.
  // That a table then fits its card is for the browser.
  const reason = document.querySelector('[title="policy_sandbox_failure"]');
  const caps = [...(reason?.parentElement?.classList ?? [])].filter((name) => name.includes(':max-w-'));
  expect(caps.map((name) => name.split(':')[0])).toEqual(['@max-[40rem]/table', '@min-[40rem]/table']);
  const named = reason?.closest('[class~="@container/table"]');
  expect(named?.querySelector('table')?.getAttribute('aria-label')).toBe('Gyms');
  // Cut, never hidden: nothing in the verdict's cell leaves the table.
  const leaving = [...document.querySelectorAll('tbody td:last-child *')].filter((item) =>
    (item.getAttribute('class') ?? '').includes(':hidden'),
  );
  expect(leaving.map((item) => item.textContent)).toEqual([]);
});
