/**
 * What this folder's tests share, where more than one test file needs it: readers of the page and
 * a walk over JSON. The kit every folder uses is `@/test/dom`; the app never imports this file.
 */

/** Everything the page says, top to bottom. */
export const page = (): string => document.body.textContent ?? '';

/** The value next to the build detail labelled `label`. */
export const fact = (label: string) =>
  [...document.querySelectorAll('dt')].find((item) => item.textContent === label)?.nextElementSibling
    ?.textContent;

/** The builds table's row of build `id`, if it is on the page. */
export const buildRow = (id: string) => document.querySelector(`[role="row"][data-key="${id}"]`);

/** What the builds table says where its rows would be. */
export const tableBody = () => document.querySelector('tbody')?.textContent;

/** The name of the placeholder that stands where the table's rows will be, while there is one. */
export const tableLoading = () => document.querySelector('tbody [role="status"]')?.getAttribute('aria-label');

/** The Files tree's row of the file `path`, or of a folder when it ends with "/". */
export const treeRow = (path: string) => document.querySelector(`[role="treeitem"][data-id="${path}"]`);

/** Every string in `value`, at any depth; with `wanted`, only those held under a key it accepts. */
export function strings(value: unknown, wanted: (key: string) => boolean = () => true, key = ''): string[] {
  if (typeof value === 'string') return wanted(key) ? [value] : [];
  if (Array.isArray(value)) return value.flatMap((item) => strings(item, wanted, key));
  if (value === null || typeof value !== 'object') return [];
  return Object.entries(value).flatMap(([name, item]) => strings(item, wanted, name));
}
