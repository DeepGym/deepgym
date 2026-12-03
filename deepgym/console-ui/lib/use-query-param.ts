'use client';

import { usePathname, useRouter, useSearchParams } from 'next/navigation';
import { useCallback } from 'react';

/**
 * How a change to the query lands in the browser's history: `replace` rewrites the entry the page
 * is on, `push` adds one after it, so Back leads to the page as it was before the change.
 */
export type QueryHistory = 'replace' | 'push';

/** Write an edited copy of the URL query, without scrolling. */
function useEditQuery(): (edit: (params: URLSearchParams) => void, history?: QueryHistory) => void {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  return useCallback(
    (edit: (params: URLSearchParams) => void, history: QueryHistory = 'replace') => {
      const next = new URLSearchParams(params.toString());
      edit(next);
      const query = next.toString();
      router[history](query ? `${pathname}?${query}` : pathname, { scroll: false });
    },
    [params, pathname, router],
  );
}

/**
 * Read and write one URL query parameter, so drawers and filters are deep-linkable. A write
 * replaces the history entry unless it asks for `push`: a filter is a change to the page it is on,
 * while an item opened from a list is a place Back has to lead away from.
 */
export function useQueryParam(
  name: string,
): [string | null, (value: string | null, history?: QueryHistory) => void] {
  const params = useSearchParams();
  const edit = useEditQuery();
  const set = useCallback(
    (value: string | null, history?: QueryHistory) =>
      edit((next) => {
        if (value === null || value === '') next.delete(name);
        else next.set(name, value);
      }, history),
    [name, edit],
  );
  return [params.get(name), set];
}

/** The value of a URL parameter when it is one of `known`, else the first of them, the default. */
export const oneOf = <T extends string>(known: readonly T[], value: string | null): T =>
  known.find((item) => item === value) ?? known[0];

/**
 * The tab of a page that keeps it in the URL (`?name=`): the first of `tabs` when the URL names
 * none, or one the page does not have. Choosing the first leaves the address without it.
 */
export function useUrlTab<T extends { value: string }>(
  name: string,
  tabs: readonly T[],
): [T, (value: string) => void] {
  const [named, setNamed] = useQueryParam(name);
  const tab = tabs.find((item) => item.value === named) ?? tabs[0];
  return [tab, (value) => setNamed(value === tabs[0].value ? null : value)];
}

/** Read and replace repeatable URL query parameters (`?verdict=pass&verdict=fail`), all values of each. */
export function useQueryLists(
  names: readonly string[],
): [Record<string, string[]>, (value: Record<string, string[]>) => void] {
  const params = useSearchParams();
  const edit = useEditQuery();
  const values = Object.fromEntries(names.map((name) => [name, params.getAll(name)]));
  const set = (value: Record<string, string[]>) =>
    edit((next) => {
      for (const name of names) {
        next.delete(name);
        for (const item of value[name] ?? []) next.append(name, item);
      }
    });
  return [values, set];
}
