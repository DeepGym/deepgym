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
  /** The API answered 404: no such item, or one it leaves out, as a run nothing judged. */
  notFound: boolean;
}

/**
 * A detail page while it has no item to show: there is none by that id, it could not load, it is
 * loading, or the address names none. The page's own header comes with the item. Not found is a
 * plain empty state, the same for an unknown id and a hidden one: no error and no API message.
 */
export function NotLoaded({ title, list, id, error, notFound }: NotLoadedProps) {
  const noun = title.toLowerCase();
  const openOne = (
    <span>
      Open one from <TextLink href={list.href}>{list.label}</TextLink>.
    </span>
  );
  return (
    <>
      <PageHeader breadcrumb={[list]} title={title} />
      {notFound ? (
        <EmptyState title={`${title} not found`}>{openOne}</EmptyState>
      ) : error ? (
        <LoadError what={`${noun} ${id}`} error={error} />
      ) : id ? (
        <Loading label={`Loading ${noun} ${id}`} />
      ) : (
        <EmptyState title={`No ${noun} selected`}>{openOne}</EmptyState>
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
