'use client';

import { RiArrowDownSLine, RiSearchLine } from '@remixicon/react';
import { usePathname, useRouter } from 'next/navigation';
import { type ReactNode, useEffect, useState } from 'react';
import { Button } from '@/components/affect/button-clean';
import { DropdownMenu } from '@/components/affect/dropdown-menu-clean';
import { IconButton } from '@/components/affect/icon-button-clean';
import { PhoneBarActions } from '@/components/ui/page-header';
import { isActive, NAV, NAV_GROUPS, type NavItem } from '@/lib/nav';
import { useHotkey } from '@/lib/use-hotkey';
import { CommandPalette } from './command-palette';
import { Logo } from './logo';
import { Sidebar } from './sidebar';
import { ThemeToggle } from './theme-toggle';

function NavChord({ item }: { item: NavItem }) {
  const router = useRouter();
  useHotkey(item.chord, () => router.push(item.href));
  return null;
}

interface MobileBarProps {
  onSearch: () => void;
  /** Takes the element a top-level page's actions are put in. */
  actionsRef: (element: HTMLElement | null) => void;
}

/**
 * The bar that stands in for the sidebar on a phone: the wordmark, the pages in a menu, the page's
 * actions, search, theme. Actions too wide for the line take a second one.
 */
function MobileBar({ onSearch, actionsRef }: MobileBarProps) {
  const pathname = usePathname();
  const router = useRouter();
  const current = NAV.find((item) => isActive(item.href, pathname));
  return (
    <header className="flex min-h-11 shrink-0 flex-wrap items-center gap-x-2 gap-y-1 border-b border-separator-border px-3 py-1.5 md:hidden">
      <Logo className="text-lg" />
      <DropdownMenu
        aria-label="Pages"
        items={NAV_GROUPS.flatMap((group, groupIndex) =>
          group.items.map((item, index) => ({
            label: item.label,
            icon: <item.icon />,
            checked: item === current,
            divider: groupIndex > 0 && index === 0,
            onSelect: () => router.push(item.href),
          })),
        )}
        trigger={({ triggerProps }) => (
          <Button variant="ghost" size="sm" iconRight={<RiArrowDownSLine />} {...triggerProps}>
            {current?.label ?? 'Pages'}
          </Button>
        )}
      />
      <div ref={actionsRef} className="ms-auto flex items-center gap-2" />
      <div className="flex items-center gap-1">
        <IconButton size="sm" icon={<RiSearchLine />} label="Search" onClick={onSearch} />
        <ThemeToggle />
      </div>
    </header>
  );
}

/**
 * Page frame: the sidebar on the window background and the pages in one inset panel that uses the
 * whole width. A page's own top bar (PageHeader) sticks to the top of the panel; on a phone its
 * actions go into the bar that stands in for the sidebar.
 */
export function AppShell({ children }: { children: ReactNode }) {
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [phoneBarActions, setPhoneBarActions] = useState<HTMLElement | null>(null);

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
      <div className="flex min-w-0 flex-1 flex-col md:py-1.5 md:pe-1.5">
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-background-full md:rounded-xl md:border md:border-separator-border">
          <MobileBar onSearch={() => setPaletteOpen(true)} actionsRef={setPhoneBarActions} />
          <main className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
            <PhoneBarActions value={phoneBarActions}>
              <div className="p-4">{children}</div>
            </PhoneBarActions>
          </main>
        </div>
      </div>
      <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} />
    </div>
  );
}
