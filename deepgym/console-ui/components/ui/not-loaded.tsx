import { EmptyState } from './empty-state';
import { Loading } from './loading';
import { Notice } from './notice';
import { PageHeader } from './page-header';
import { TextLink } from './text-link';

interface NotLoadedProps {
  /** What the page shows, as its title: "Run", "Task set". */
  title: string;
  /** The page that lists them: the breadcrumb, and where the empty state leads. */
  list: { label: string; href: string };
  /** The id in the address; null when the address names none. */
  id: string | null;
  /** Why the item did not load, when it did not. */
  error: string | undefined;
}

/**
 * A detail page while it has no item to show: the item could not load, it is loading, or the
 * address names none. The page's own header comes with the item.
 */
export function NotLoaded({ title, list, id, error }: NotLoadedProps) {
  const noun = title.toLowerCase();
  return (
    <>
      <PageHeader breadcrumb={[list]} title={title} />
      {error ? (
        <LoadError what={`${noun} ${id}`} error={error} />
      ) : id ? (
        <Loading label={`Loading ${noun} ${id}`} />
      ) : (
        <EmptyState title={`No ${noun} selected`}>
          <span>
            Open one from <TextLink href={list.href}>{list.label}</TextLink>.
          </span>
        </EmptyState>
      )}
    </>
  );
}

interface LoadErrorProps {
  /** What did not load, as the sentence names it: "this run", "the task sets". */
  what: string;
  /** Why the last request failed, when it did. */
  error: string | undefined;
  /** The page still shows what an earlier request loaded, so only a refresh failed. */
  stale?: boolean;
  className?: string;
}

/**
 * Why a page does not show the latest of something: it never loaded, or a refresh failed and the
 * page shows what loaded last. Where no notice says it, a table or a card's list that has no rows
 * to show says it in its own empty state, with `TableLoadError`.
 */
export function LoadError({ what, error, stale, className }: LoadErrorProps) {
  if (!error) return null;
  return (
    <Notice tone="error" className={className}>
      {stale ? `Could not refresh ${what}, so the page shows what loaded last` : `Could not load ${what}`}:{' '}
      {error}
    </Notice>
  );
}

/**
 * The empty state of a table, or of a card's list, that has no rows to show after a request for
 * them failed: what did not load, then why, on its one line. It is announced like the notice, so
 * it stands only where no notice above it says the same.
 */
export function TableLoadError({ what, error }: { what: string; error: string }) {
  return (
    <div role="alert">
      <EmptyState title={`Could not load ${what}`}>{error}</EmptyState>
    </div>
  );
}
