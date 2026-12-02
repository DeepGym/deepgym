'use client';

import Link from 'next/link';
import { usePathname, useRouter } from 'next/navigation';
import { type ReactNode, useEffect, useState } from 'react';
import { isActive, NAV, type NavItem } from '@/lib/nav';
import { useHotkey } from '@/lib/use-hotkey';
import { cx } from '@/utils/cx';
import { CommandPalette } from './command-palette';
import { SearchButton } from './search-button';
import { Sidebar } from './sidebar';
import { ThemeToggle } from './theme-toggle';

function NavChord({ item }: { item: NavItem }) {
  const router = useRouter();
  useHotkey(item.chord, () => router.push(item.href));
  return null;
}

/** Page frame: sidebar on the window background, pages in an inset panel; a top bar on phones. */
export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [paletteOpen, setPaletteOpen] = useState(false);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setPaletteOpen((open) => !open);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-background-shell">
      {NAV.map((item) => (
        <NavChord key={item.href} item={item} />
      ))}
      <div className="hidden w-60 shrink-0 md:block">
        <Sidebar onSearch={() => setPaletteOpen(true)} />
      </div>
      <div className="flex min-w-0 flex-1 flex-col md:py-2 md:pe-2">
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-background-full md:rounded-2xl md:border md:border-separator-border">
          <header className="flex h-14 shrink-0 items-center gap-3 border-b border-separator-border px-4 md:hidden">
            <SearchButton onPress={() => setPaletteOpen(true)} />
            <ThemeToggle />
          </header>
          <nav
            aria-label="Pages"
            className="scrollbar-thin flex shrink-0 gap-1 overflow-x-auto border-b border-separator-border px-4 py-2 md:hidden"
          >
            {NAV.map((item) => {
              const active = isActive(item.href, pathname);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={active ? 'page' : undefined}
                  className={cx(
                    'flex shrink-0 items-center gap-1.5 rounded-lg px-2.5 py-1 text-body-2-medium',
                    active
                      ? 'bg-background-secondary-hover text-text-primary'
                      : 'text-text-secondary hover:bg-background-secondary-hover',
                  )}
                >
                  <item.icon aria-hidden className="size-4" />
                  {item.label}
                </Link>
              );
            })}
          </nav>
          <main className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
            <div className="mx-auto w-full max-w-[1440px] px-4 pt-4 pb-12 md:px-8 md:pt-6">{children}</div>
          </main>
        </div>
      </div>
      <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} />
    </div>
  );
}
