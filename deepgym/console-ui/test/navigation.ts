import { mock } from 'bun:test';

/**
 * What next/navigation hands components in tests: a router that records navigations, and the
 * current path and query. Import this before the component under test, and `reset` per test.
 */
export const navigation = {
  router: {
    push: mock((_href: string, _options?: { scroll: boolean }) => {}),
    replace: mock((_href: string, _options?: { scroll: boolean }) => {}),
    back: mock(() => {}),
  },
  pathname: '/',
  search: new URLSearchParams(),
  reset(pathname: string, search = '') {
    navigation.pathname = pathname;
    navigation.search = new URLSearchParams(search);
    navigation.router.push.mockClear();
    navigation.router.replace.mockClear();
    navigation.router.back.mockClear();
  },
};

/** The address the page last asked for. */
export const address = () => navigation.router.replace.mock.calls.at(-1)?.[0];

mock.module('next/navigation', () => ({
  useRouter: () => navigation.router,
  usePathname: () => navigation.pathname,
  useSearchParams: () => navigation.search,
}));
