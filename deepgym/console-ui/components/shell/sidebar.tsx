'use client';

import { RiBookOpenLine } from '@remixicon/react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Kbd } from '@/components/base/kbd/kbd';
import { isActive, NAV } from '@/lib/nav';
import { cx } from '@/utils/cx';
import { SearchButton } from './search-button';
import { ThemeToggle } from './theme-toggle';

/** Left navigation on the window background (md and up): wordmark, search, pages, docs and theme. */
export function Sidebar({ onSearch }: { onSearch: () => void }) {
  const pathname = usePathname();
  return (
    <aside aria-label="Console navigation" className="flex h-full w-full flex-col gap-4 px-3 py-4">
      <p className="px-2 font-wordmark text-xl font-bold tracking-tight text-text-primary">DeepGym</p>
      <SearchButton onPress={onSearch} />
      <nav className="flex flex-col gap-0.5">
        {NAV.map((item) => {
          const active = isActive(item.href, pathname);
          return (
            <Link
              key={item.href}
              href={item.href}
              aria-current={active ? 'page' : undefined}
              className={cx(
                'group flex h-9 items-center gap-2.5 rounded-lg px-2 outline-none transition-colors focus-visible:ring-2 focus-visible:ring-border-focus-ring',
                active ? 'bg-background-secondary-hover' : 'hover:bg-background-secondary-hover',
              )}
            >
              <item.icon
                aria-hidden
                className={cx(
                  'size-4.5 shrink-0',
                  active ? 'text-text-primary' : 'text-foreground-icon-secondary',
                )}
              />
              <span
                className={cx(
                  'flex-1 text-body-medium',
                  active ? 'text-text-primary' : 'text-text-secondary',
                )}
              >
                {item.label}
              </span>
              {!active && <Kbd className="hidden group-hover:inline-flex">{item.chord}</Kbd>}
            </Link>
          );
        })}
      </nav>
      <div className="mt-auto flex items-center gap-2">
        <a
          href="/docs"
          className="flex flex-1 items-center gap-2 rounded-lg p-2 text-body-2-medium text-text-secondary outline-none hover:bg-background-secondary-hover focus-visible:ring-2 focus-visible:ring-border-focus-ring"
        >
          <RiBookOpenLine aria-hidden className="size-4 text-foreground-icon-secondary" />
          API reference
        </a>
        <ThemeToggle />
      </div>
    </aside>
  );
}
