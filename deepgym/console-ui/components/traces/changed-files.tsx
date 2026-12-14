import { Fragment } from 'react';
import { hiddenOnPage } from '@/lib/account';
import { formatBytes, plural } from '@/lib/format';
import type { FileChange } from '@/lib/types';
import { SECTION, SECTION_TITLE } from './styles';

/** A path inside a folder whose name starts with a dot: settings and caches, mostly. */
const IN_DOT_FOLDER = /(^|\/)\.[^/]+\//;

/**
 * A path that may break after any slash when it is wider than its line. Each part up to its slash
 * is one box that moves to the next line whole, so a name never splits at a hyphen; inside it
 * breaks only when that part alone is wider than the line.
 */
function PathText({ path }: { path: string }) {
  // Hidden before it is split into parts, which the page filter reads one at a time.
  const parts = hiddenOnPage(path).split(/(?<=\/)/);
  return (
    <span className="min-w-0 flex-1 font-mono text-body-2-regular text-text-primary">
      {parts.map((part, at) => (
        // The parts of one path keep their order, so a part's place is its key.
        <Fragment key={at}>
          {at > 0 && <wbr />}
          <span className="inline-block max-w-full break-words">{part}</span>
        </Fragment>
      ))}
    </span>
  );
}

/** Files as rows: the path, what happened to it, and its size; a deleted file has none. */
function FileRows({ files, label }: { files: FileChange[]; label: string }) {
  return (
    <ul aria-label={label} className="divide-y divide-separator-border">
      {files.map(({ path, change, size_bytes }) => (
        <li key={path} className="flex min-h-8 flex-wrap items-center gap-x-3 gap-y-1 py-1.5">
          <PathText path={path} />
          <span className="text-caption-1-medium text-text-secondary">{change}</span>
          {size_bytes !== null && (
            <span className="text-caption-1-regular text-text-tertiary tabular-nums">
              {formatBytes(size_bytes)}
            </span>
          )}
        </li>
      ))}
    </ul>
  );
}

/**
 * Every file a desktop episode left created, changed or deleted on disk, in the server's order (by
 * path). The ones inside dot folders, settings and caches mostly, come last behind one fold, so the
 * files a reader looks for lead; none is left out. No contents were recorded, so none show.
 */
export function ChangedFiles({ files }: { files: FileChange[] }) {
  const { shown = [], hidden = [] } = Object.groupBy(files, ({ path }) =>
    IN_DOT_FOLDER.test(path) ? 'hidden' : 'shown',
  );
  return (
    <section aria-label="Changed on disk" className={SECTION}>
      <h2 className={SECTION_TITLE}>Changed on disk</h2>
      {shown.length > 0 && <FileRows files={shown} label="Files changed on disk" />}
      {hidden.length > 0 && (
        // As the task in the page header opens: a plain summary keeps the browser's own marker.
        <details className="text-body-2-regular">
          <summary className="cursor-pointer rounded-md text-caption-1-medium text-text-secondary outline-none focus-visible:ring-2 focus-visible:ring-border-focus-ring">
            {plural(hidden.length, 'file')} in hidden folders, such as settings and caches
          </summary>
          <FileRows files={hidden} label="Files changed on disk in hidden folders" />
        </details>
      )}
    </section>
  );
}
