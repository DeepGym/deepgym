'use client';

import { usePathname, useRouter, useSearchParams } from 'next/navigation';
import { useCallback } from 'react';

/** Replace the URL query with an edited copy, without scrolling or adding history. */
function useReplaceQuery(): (edit: (params: URLSearchParams) => void) => void {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  return useCallback(
    (edit: (params: URLSearchParams) => void) => {
      const next = new URLSearchParams(params.toString());
      edit(next);
      const query = next.toString();
      router.replace(query ? `${pathname}?${query}` : pathname, { scroll: false });
    },
    [params, pathname, router],
  );
}

/** Read and replace one URL query parameter, so drawers and filters are deep-linkable. */
export function useQueryParam(name: string): [string | null, (value: string | null) => void] {
  const params = useSearchParams();
  const replace = useReplaceQuery();
  const set = useCallback(
    (value: string | null) =>
      replace((next) => {
        if (value === null || value === '') next.delete(name);
        else next.set(name, value);
      }),
    [name, replace],
  );
  return [params.get(name), set];
}

/** Read and replace repeatable URL query parameters (`?verdict=pass&verdict=fail`), all values of each. */
export function useQueryLists(
  names: readonly string[],
): [Record<string, string[]>, (value: Record<string, string[]>) => void] {
  const params = useSearchParams();
  const replace = useReplaceQuery();
  const values = Object.fromEntries(names.map((name) => [name, params.getAll(name)]));
  const set = (value: Record<string, string[]>) =>
    replace((next) => {
      for (const name of names) {
        next.delete(name);
        for (const item of value[name] ?? []) next.append(name, item);
      }
    });
  return [values, set];
}
