'use client';

import { RiBookOpenLine } from '@remixicon/react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { useEffect, useState } from 'react';
import { Kbd } from '@/components/affect/kbd-clean';
import { Tooltip } from '@/components/affect/tooltip-clean';
import { isActive, NAV_GROUPS, type NavItem } from '@/lib/nav';
import { CHORD_WINDOW_MS, isTyping } from '@/lib/use-hotkey';
import { cx } from '@/utils/cx';
import { Logo } from './logo';
import { SearchButton } from './search-button';
import { ThemeToggle } from './theme-toggle';

/** True for a moment after `g` is pressed outside a field: the window in which a go-to shortcut completes. */
function useChordHints(): boolean {
  const [armed, setArmed] = useState(false);
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const onKeyDown = (event: KeyboardEvent) => {
      clearTimeout(timer);
      const starts =
        event.key === 'g' && !event.metaKey && !event.ctrlKey && !event.altKey && !isTyping(event.target);
      setArmed(starts);
      if (starts) timer = setTimeout(() => setArmed(false), CHORD_WINDOW_MS);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      clearTimeout(timer);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);
  return armed;
}

/** One page: an icon and a word. Its shortcut shows in the tooltip, and on the row only after `g`. */
function NavRow({ item, active, hinting }: { item: NavItem; active: boolean; hinting: boolean }) {
  return (
    <Tooltip content="Shortcut" shortcut={item.chord.toUpperCase()} side="right" delay={700}>
      <Link
        href={item.href}
        aria-current={active ? 'page' : undefined}
        className={cx(
          'flex h-7 items-center gap-2 rounded-md px-2 text-body-regular outline-none transition-colors focus-visible:ring-2 focus-visible:ring-border-focus-ring',
          active
            ? 'bg-background-tertiary-default text-text-primary'
            : 'text-text-secondary hover:bg-background-secondary-hover hover:text-text-primary',
        )}
      >
        <item.icon
          aria-hidden
          className={cx('size-4 shrink-0', active ? 'text-text-primary' : 'text-foreground-icon-secondary')}
        />
        <span className="min-w-0 flex-1 truncate">{item.label}</span>
        {hinting && <Kbd keys={item.chord.split(' ')[1]} />}
      </Link>
    </Tooltip>
  );
}

/** Left navigation on the window background (md and up): wordmark, search, pages in groups, docs and theme. */
export function Sidebar({ onSearch }: { onSearch: () => void }) {
  const pathname = usePathname();
  const hinting = useChordHints();
  return (
    <aside aria-label="DeepGym navigation" className="flex h-full w-full flex-col px-2 pb-2">
      <div className="flex h-12 shrink-0 items-center px-2">
        <Logo />
      </div>
      <SearchButton onPress={onSearch} />
      <nav className="scrollbar-thin mt-3 flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto">
        {NAV_GROUPS.map((group) => (
          <div key={group.label ?? 'top'}>
            {group.label && (
              <p aria-hidden className="px-2 pb-1 text-section-label text-text-tertiary">
                {group.label}
              </p>
            )}
            <ul aria-label={group.label} className="flex flex-col gap-px">
              {group.items.map((item) => (
                <li key={item.href}>
                  <NavRow item={item} active={isActive(item.href, pathname)} hinting={hinting} />
                </li>
              ))}
            </ul>
          </div>
        ))}
      </nav>
      <div className="flex shrink-0 items-center gap-1 pt-2">
        <a
          href="/docs"
          className="flex h-7 flex-1 items-center gap-2 rounded-md px-2 text-body-2-regular text-text-secondary outline-none transition-colors hover:bg-background-secondary-hover hover:text-text-primary focus-visible:ring-2 focus-visible:ring-border-focus-ring"
        >
          <RiBookOpenLine aria-hidden className="size-4 shrink-0 text-foreground-icon-secondary" />
          API reference
        </a>
        <ThemeToggle />
      </div>
    </aside>
  );
}
