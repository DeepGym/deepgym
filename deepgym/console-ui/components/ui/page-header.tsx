'use client';

import { useRouter } from 'next/navigation';
import { createContext, type MouseEvent, type ReactNode, useContext } from 'react';
import { createPortal } from 'react-dom';
import { Breadcrumb } from '@/components/affect/breadcrumb-clean';
import { usePhone } from '@/lib/use-phone';
import { cx } from '@/utils/cx';

/** A parent page to go back to, or a plain label (an id) shown after the title. */
export type Crumb = { label: string; href: string } | { label: ReactNode; href?: undefined };

/**
 * Where a top-level page's actions go on a phone: an element in the bar that stands in for the
 * sidebar. Null until that bar is on the page, undefined outside the app frame.
 */
export const PhoneBarActions = createContext<HTMLElement | null | undefined>(undefined);

interface PageHeaderProps {
  /** The page's name: the last crumb, and the page's h1. */
  title: string;
  /** One quiet line of facts after the title; it gives way first when the bar is narrow. */
  description?: ReactNode;
  /** A detail page's trail, parents first. Crumbs without a link follow the title in quiet text. */
  breadcrumb?: Crumb[];
  actions?: ReactNode;
  /** The page's tab row, under the bar. */
  tabs?: ReactNode;
}

const isParent = (crumb: Crumb): crumb is { label: string; href: string } => crumb.href !== undefined;

/**
 * The top bar of a page: breadcrumbs ending in the page's name, then its actions. It sticks to the
 * top of the panel and spans it, so it undoes the panel's 16px padding. There is no title block.
 *
 * On a phone the bar above it already names a top-level page and takes its actions, so the lone
 * crumb is left out there, and the whole row with it when nothing else is left to put in it. That
 * bar has room for one short button: a control that filters the page belongs in the page there.
 */
export function PageHeader({ title, description, breadcrumb = [], actions, tabs }: PageHeaderProps) {
  const router = useRouter();
  const phoneBar = useContext(PhoneBarActions);
  const phone = usePhone();
  const go = (href: string) => (event: MouseEvent<HTMLElement>) => {
    // Leave new-tab and new-window clicks to the browser.
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
    event.preventDefault();
    router.push(href);
  };
  const parents = breadcrumb.filter(isParent);
  const facts = breadcrumb.filter((crumb) => !isParent(crumb));
  const topLevel = parents.length === 0;
  // Known before the bar is on the page, so the row never shows for a moment on a phone.
  const phoneBarHasActions = topLevel && phoneBar !== undefined;
  const moved = phoneBarHasActions && phone;
  return (
    <header className="sticky top-0 z-10 -mx-4 -mt-4 mb-4 bg-background-full">
      {/* Outside the row, which a phone may leave out: the page keeps its heading there. */}
      <h1 className="sr-only">{title}</h1>
      <div
        className={cx(
          'flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1 border-b border-separator-border px-4 py-1.5',
          topLevel && facts.length === 0 && (phoneBarHasActions || !actions) && 'max-md:hidden',
        )}
      >
        {/* On a wrapper: the breadcrumb part sets its own display, so a class on it could not hide it. */}
        <div className={cx('min-w-0', topLevel && 'max-md:hidden')}>
          <Breadcrumb
            className="min-w-0"
            items={[
              ...parents.map(({ label, href }) => ({ label, href, onClick: go(href) })),
              { label: title },
            ]}
          />
        </div>
        {facts.map((crumb, index) => (
          <span key={index} className="text-caption-1-regular text-text-tertiary">
            {crumb.label}
          </span>
        ))}
        {description && (
          <p className="hidden min-w-0 flex-1 truncate text-caption-1-regular text-text-tertiary lg:block">
            {description}
          </p>
        )}
        {actions && !moved && (
          <div className="ms-auto flex shrink-0 flex-wrap items-center gap-2">{actions}</div>
        )}
      </div>
      {actions && moved && phoneBar && createPortal(actions, phoneBar)}
      {tabs && <div className="px-4">{tabs}</div>}
    </header>
  );
}
