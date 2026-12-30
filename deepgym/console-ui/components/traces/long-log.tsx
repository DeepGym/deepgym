'use client';

import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { Pagination } from '@/components/affect/pagination-clean';
import { CopyButton } from '@/components/ui/copy-button';
import { DownloadButton } from '@/components/ui/download-button';
import { HIDDEN_ALREADY, hiddenOnPage } from '@/lib/account';
import { formatCount } from '@/lib/format';
import { joinedSections, sectionPages, type TextPage, textPages } from '@/lib/log-pages';
import type { LogSection } from '@/lib/trace';
import { cx } from '@/utils/cx';
import { NOTE, SECTION } from './styles';

interface PagesBarProps {
  /** What is in pages. */
  noun: 'Line' | 'Section';
  /** The first and the last of them on this page, as the bar names them. */
  first: string;
  last: string;
  total: number;
  /** Makes the whole as text, to copy or to download as `file`. */
  whole: () => string;
  file: string;
  /** What a screen reader calls the pager. */
  label: string;
  page: number;
  pageCount: number;
  onPageChange: (page: number) => void;
}

/** How much of a whole is on the page ("Lines 12 to 40 of 3,744"), the whole to keep, and the way to the rest. */
function PagesBar(props: PagesBarProps) {
  const { noun, first, last, total, whole, file, label, page, pageCount, onPageChange } = props;
  const all = `all ${noun.toLowerCase()}s`;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center gap-1">
        <p className={cx(NOTE, 'me-1')}>
          {first === last ? `${noun} ${first}` : `${noun}s ${first} to ${last}`} of {formatCount(total)}
        </p>
        <CopyButton text={whole} label={`Copy ${all}`} />
        <DownloadButton text={whole} file={file} label={`Download ${all}`} />
      </div>
      {/* No numbers beside the current page: the first and the last then fit a phone as well. */}
      <Pagination
        aria-label={label}
        page={page}
        pageCount={pageCount}
        onPageChange={onPageChange}
        siblings={0}
      />
    </div>
  );
}

interface LogBlockProps {
  title: string;
  code: string;
  /** The number that the first line of `code` has in the whole text. */
  first: number;
  atEnd: boolean;
  copyable: boolean;
}

/** A text in the code block, never taller than most of the window, opened at its end or its beginning. */
function LogBlock({ title, code, first, atEnd, copyable }: LogBlockProps) {
  const block = useRef<HTMLDivElement>(null);

  // The block counts from 1 in whatever it is given, so after each render its numbers are put right.
  useLayoutEffect(() => {
    if (first === 1) return;
    const numbers = block.current?.querySelectorAll('.ui-codec__ln') ?? [];
    const digits = String(first + numbers.length - 1).length;
    for (const [nth, number] of numbers.entries()) {
      number.textContent = String(first + nth).padStart(digits, '\u00a0');
    }
  });
  useLayoutEffect(() => {
    const scroller = block.current?.querySelector('.ui-codec__scroll');
    if (scroller && atEnd) scroller.scrollTop = scroller.scrollHeight;
  }, [atEnd]);

  return (
    <div ref={block}>
      <CodeBlock code={code} filename={title} wrap showLineNumbers maxHeight="60dvh" copyable={copyable} />
    </div>
  );
}

/** The first and the last line of a page by number, one that is cut at an edge as "812 (in part)". */
function lineNames(pages: TextPage[], page: number): { first: string; last: string } {
  const { first, last } = pages[page - 1];
  const cut = new Set([pages[page - 2]?.last, pages[page]?.first]);
  const name = (line: number) => `${formatCount(line)}${cut.has(line) ? ' (in part)' : ''}`;
  return { first: name(first), last: name(last) };
}

/**
 * One text of a long log, opened at its end, as a terminal leaves it: that is where a test run says
 * what failed, and a CLI why it stopped. A text too long for one page shows a page at a time. Every
 * page fills the block, so nothing around it moves when a page is turned.
 */
export function LogText({ section: { title, text }, file }: { section: LogSection; file: string }) {
  // The account is hidden before the cuts: half of a home folder on a page of its own would show.
  const pages = useMemo(() => textPages(hiddenOnPage(text)), [text]);
  const [view, setView] = useState({ page: pages.length, atEnd: true });
  const page = Math.min(view.page, pages.length);
  if (pages.length === 1) return <LogBlock title={title} code={text} first={1} atEnd copyable />;

  // Turned back, a page opens at its end, where the reader comes from; so does the last one, jumped to.
  const turn = (to: number) =>
    setView({ page: to, atEnd: to === page - 1 || (to === pages.length && to !== page + 1) });
  return (
    <section className={SECTION} {...HIDDEN_ALREADY}>
      <LogBlock
        key={page}
        title={title}
        code={pages[page - 1].text}
        first={pages[page - 1].first}
        atEnd={view.atEnd}
        copyable={false}
      />
      <PagesBar
        noun="Line"
        {...lineNames(pages, page)}
        total={pages[pages.length - 1].last}
        whole={() => text}
        file={file}
        label={`${title} pages`}
        page={page}
        pageCount={pages.length}
        onPageChange={turn}
      />
    </section>
  );
}

/**
 * A log too long to be on the page whole (`isLongLog`). Its sections keep their order, an error and
 * what the verifier printed first, and none is taller than most of the window, so the next is in
 * reach. More sections than a page takes are in pages too.
 */
export function LongLog({ sections, name }: { sections: LogSection[]; name: string }) {
  const pages = useMemo(() => sectionPages(sections), [sections]);
  const [page, setPage] = useState(1);
  const shown = pages[page - 1];
  const before = pages.slice(0, page - 1).flat().length;
  return (
    <div className="flex flex-col gap-3">
      {pages.length > 1 && (
        <PagesBar
          noun="Section"
          first={formatCount(before + 1)}
          last={formatCount(before + shown.length)}
          total={sections.length}
          whole={() => joinedSections(sections)}
          file={`${name}.log`}
          label="Log pages"
          page={page}
          pageCount={pages.length}
          onPageChange={setPage}
        />
      )}
      {shown.map((section) => (
        <LogText
          key={section.key}
          section={section}
          file={`${name}-${section.title.replaceAll(' ', '-')}.log`}
        />
      ))}
      {/* Far below the pager, the last section of a page would pass for the end of the log. */}
      {page < pages.length && (
        <p className={NOTE}>
          The log goes on with section {formatCount(before + shown.length + 1)} on the next page.
        </p>
      )}
    </div>
  );
}
