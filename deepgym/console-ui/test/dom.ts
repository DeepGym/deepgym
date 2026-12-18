import { jest, mock, spyOn } from 'bun:test';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';

const roots = new Set<Root>();

/** The width happy-dom gives its window: past the `md` breakpoint, so a page renders as on a desktop. */
const DESKTOP_WIDTH = 1024;

/** Give the window a phone's width until `cleanup`, for code that asks through a media query. */
export function phone() {
  window.innerWidth = 390;
}

/** Give the window a wide desktop's width until `cleanup`: past `xl`, where a page has room to split. */
export function wideWindow() {
  window.innerWidth = 1440;
}

/** Name the account DeepGym runs as in the page's meta tags, as the server does, until `cleanup`. */
export function nameAccount(home: string, user: string) {
  for (const [name, content] of [
    ['deepgym-home', home],
    ['deepgym-user', user],
  ]) {
    const tag = document.createElement('meta');
    tag.name = name;
    tag.content = content;
    document.head.append(tag);
  }
}

/** Render `ui` into a fresh container and run its effects. */
export async function render(ui: ReactNode) {
  const container = document.body.appendChild(document.createElement('div'));
  const root = createRoot(container);
  roots.add(root);
  await act(async () => root.render(ui));
  return { container, rerender: (next: ReactNode) => act(async () => root.render(next)) };
}

/**
 * Unmount everything `render` mounted (stopping its polling), empty the page, forget the account
 * `nameAccount` named, undo spies and fake timers, and give the window its desktop width back.
 */
export function cleanup() {
  act(() => {
    for (const root of roots) root.unmount();
  });
  roots.clear();
  document.body.replaceChildren();
  for (const tag of document.head.querySelectorAll('meta[name^="deepgym-"]')) tag.remove();
  mock.restore();
  jest.useRealTimers();
  window.innerWidth = DESKTOP_WIDTH;
}

/**
 * Let answered fetches, their body parsing and the renders they cause finish. setImmediate runs
 * once all pending promise callbacks have, and bun's fake timers leave it real.
 */
export const settle = () => act(() => new Promise<void>((resolve) => setImmediate(resolve)));

/** The button whose whole text is `text`, if one is on the page. */
export const button = (text: string) =>
  [...document.querySelectorAll('button')].find((item) => item.textContent?.trim() === text);

/** The button whose text starts with `text`, such as a filter that ends in its count. */
export const buttonStartingWith = (text: string) =>
  [...document.querySelectorAll('button')].find((item) => item.textContent?.trim().startsWith(text));

/** The option of a segmented control whose text starts with `label`, if one is on the page. */
export const radio = (label: string) =>
  [...document.querySelectorAll('[role="radio"]')].find((item) => item.textContent?.startsWith(label));

/** The cells of the grid of a verifier's checks, in order. */
export const checkCells = () => [...document.querySelectorAll('ul[aria-label="Checks"] button')];

/** The alert on the page, if one is shown. */
export const alert = () => document.querySelector('[role="alert"]');

/** What each notice of that role says: an error is an alert, any other notice a status. */
export const notices = (role: 'alert' | 'status') =>
  [...document.querySelectorAll(`[role="${role}"]`)].map((notice) => notice.textContent);

/** What each alert on the page says. */
export const alerts = () => notices('alert');

/** The page's breadcrumb, if it has one. */
export const breadcrumb = () => document.querySelector('nav[aria-label="Breadcrumb"]');

/** The row that holds `text`, if there is one. */
export const row = (text: string) =>
  [...document.querySelectorAll('[role="row"]')].find((item) => item.textContent?.includes(text));

/** What that row says. */
export const rowText = (text: string) => row(text)?.textContent;

/** Everything the page says, as one string. */
export const pageText = () => document.body.textContent ?? '';

/**
 * Whether every line titled `text` is a `NameLine`: cut where its table has room, wrapped whole in
 * a table 20rem to 40rem wide. Read by its classes, since a test has no layout. False with none.
 */
export function isNameLine(text: string): boolean {
  const lines = [...document.querySelectorAll(`[title="${text}"]`)];
  const wraps = (line: Element) =>
    line.className.split(' ').includes('@min-[20rem]:@max-[40rem]:whitespace-normal');
  return lines.length > 0 && lines.every(wraps);
}

/** What each column head on the page says, in order. */
export const columnHeaders = () =>
  [...document.querySelectorAll('[role="columnheader"]')].map((cell) => cell.textContent);

/** Each column head with whether a table short of room leaves its column out (`meta.hideBelow`). */
export const columnsLeftOut = () =>
  [...document.querySelectorAll('[role="columnheader"]')].map((head) => [
    head.textContent,
    /@max-\[\d+rem\]:hidden/.test(head.className),
  ]);

/** The column head that reads `text`, if the page has one: a press on it sorts its column. */
export const columnHead = (text: string) =>
  [...document.querySelectorAll('[role="columnheader"]')].find((head) => head.textContent === text);

/**
 * What the tip beside the column head `label` says (`ColumnHead`), once the pointer has rested on
 * it: inside a table the test DOM cannot move keyboard focus to it. Timers stay fake until `cleanup`.
 */
export async function columnTip(label: string): Promise<string | undefined> {
  jest.useFakeTimers();
  const trigger = document.querySelector(`button[aria-label="About ${label}"]`);
  const rest = new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' });
  await act(async () => trigger?.dispatchEvent(rest));
  await act(async () => jest.advanceTimersByTime(1000));
  return document.querySelector('[role="tooltip"]')?.textContent ?? undefined;
}

/** The rows of the page's table bodies, in order. */
export const bodyRows = () => [...document.querySelectorAll('tbody [role="row"]')];

/** A row that may not be on the page: a query's answer, or a place in a list. */
type Row = Element | null | undefined;

/** The cells of a row, its row header first; none for a row that is not there. */
export const rowCells = (item: Row) => [
  ...(item?.querySelectorAll('[role="rowheader"], [role="gridcell"]') ?? []),
];

/** What each cell of a row says. */
export const cellTexts = (item: Row) => rowCells(item).map((cell) => cell.textContent);

/**
 * What each cell of a row says in a table with room for every column: the line that only a narrow
 * table shows under a name is left out.
 */
export const wideCellTexts = (item: Row) =>
  rowCells(item).map((cell) =>
    [...cell.childNodes]
      .filter((node) => !(node instanceof Element && node.classList.contains('hidden')))
      .map((node) => node.textContent)
      .join(''),
  );

/**
 * What a run, a task or a row with no verdict must never read as: a rate, a score or a cost of
 * zero, or a failure. A rate of zero is "0%" with no digit before it, so "50%" is not one; a score
 * of zero is "0.00", and so is the end of a cost of zero, "$0.00".
 */
export const ZERO_OR_FAIL = /(?<!\d)0%|0\.00|fail/;

/** Click `target`, then settle. */
export async function click(target: Element | null | undefined) {
  if (!(target instanceof HTMLElement)) throw new Error('nothing to click');
  await act(async () => target.click());
  await settle();
}

/**
 * Press `key` on `target`, then settle: on the page itself unless a control is named. The key
 * bubbles and can be cancelled, as a browser sends it.
 */
export async function press(key: string, target?: EventTarget | null) {
  await act(async () => {
    (target ?? window).dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
  });
  await settle();
}

/** Type `value` into a React-controlled input, as a user would. */
export async function type(input: Element | null | undefined, value: string) {
  if (!(input instanceof HTMLInputElement)) throw new Error('no input');
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(input, value);
  await act(async () => input.dispatchEvent(new Event('input', { bubbles: true })));
}

/** A request the code under test is still waiting on. */
export interface HeldFetch {
  url: string;
  init: RequestInit | undefined;
  /** Answer it, then settle. */
  reply: (response: Response) => Promise<void>;
}

/**
 * Stand in for fetch. `answer` replies at once; requests it returns undefined for are held,
 * in the order they were made, for the test to answer in any order.
 */
export function fakeFetch(
  answer: (url: string, init?: RequestInit) => Response | undefined = () => undefined,
): HeldFetch[] {
  const held: HeldFetch[] = [];
  const fake = (input: string | URL | Request, init?: RequestInit) =>
    new Promise<Response>((resolve) => {
      const url = String(input);
      const response = answer(url, init);
      if (response) return resolve(response);
      held.push({
        url,
        init,
        reply: async (reply) => {
          resolve(reply);
          await settle();
        },
      });
    });
  // Bun's fetch type adds fetch.preconnect, which the console never calls.
  spyOn(globalThis, 'fetch').mockImplementation(fake as typeof fetch);
  return held;
}

/** Stand in for the clipboard until `cleanup`; the calls of the spy it returns hold what was copied. */
export const fakeClipboard = () => spyOn(navigator.clipboard, 'writeText').mockResolvedValue(undefined);
