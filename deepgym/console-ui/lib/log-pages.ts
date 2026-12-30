import type { LogSection } from './trace';

/*
 * How much of a log the trace page lays out at once. Laid out, a text takes about 400 bytes of memory
 * for each character and 20 KB for each line, so a log of 10 MB would take about 4 GB. A long log is
 * shown in pages instead, and all of it can be reached. Sizes are in characters, and a line counts as
 * `LINE_SIZE` more.
 */
const LINE_SIZE = 50;
/** A log up to this size is on the page whole: about a second to open, and half a gigabyte. */
const WHOLE_LOG = 1_000_000;
/** The size of a page of a longer text: a fraction of a second to turn. */
const PAGE_SIZE = 250_000;
/** How much is on a page of sections: one page of a long text, and as much again beside it. */
const SECTIONS_SIZE = 2 * PAGE_SIZE;

/** `text` with the line ends the code block sees: a lone carriage return, as in a progress bar, is one too. */
const withLineFeeds = (text: string): string => text.replace(/\r\n?/g, '\n');

/** How much room a text takes, whole. */
function sizeOf(recorded: string): number {
  const text = withLineFeeds(recorded);
  let lines = 1;
  for (let at = text.indexOf('\n'); at >= 0; at = text.indexOf('\n', at + 1)) lines += 1;
  return text.length + lines * LINE_SIZE;
}

/** Whether a log is too long to be on the page whole. */
export const isLongLog = (sections: Pick<LogSection, 'text'>[]): boolean =>
  sections.reduce((size, { text }) => size + sizeOf(text), 0) > WHOLE_LOG;

/** `at`, or one place before it, where a cut at `at` would halve a character of two places, as an emoji is. */
const besideCharacter = (text: string, at: number): number =>
  (text.codePointAt(at - 1) ?? 0) > 0xffff ? at - 1 : at;

export interface TextPage {
  text: string;
  /** The numbers of its first and last line. A line that is cut at the page's edge is on both pages. */
  first: number;
  last: number;
}

/**
 * `recorded` in pages of about `PAGE_SIZE`, which together are the whole text. A page ends where a
 * line does; only a line too long for that is cut, and continues on the next page. Each page is at
 * least half full, the last one too, so a text opened at its end shows more than its last words.
 */
export function textPages(recorded: string): TextPage[] {
  const text = withLineFeeds(recorded);
  const starts = [{ from: 0, line: 1 }];
  let size = 0;
  let line = 1;
  for (let at = 0; at < text.length; line += 1) {
    const end = text.indexOf('\n', at) + 1 || text.length;
    while (size + LINE_SIZE + end - at > PAGE_SIZE) {
      if (size < PAGE_SIZE / 2) at = besideCharacter(text, at + PAGE_SIZE - size - LINE_SIZE);
      starts.push({ from: at, line });
      size = 0;
    }
    size += LINE_SIZE + end - at;
    at = end;
  }
  if (starts.length > 1 && size < PAGE_SIZE / 2) starts.pop();
  return starts.map(({ from, line: first }, nth) => {
    const next = starts[nth + 1];
    if (!next) return { text: text.slice(from), first, last: line - 1 };
    const lineEnds = text[next.from - 1] === '\n';
    return { text: text.slice(from, next.from), first, last: lineEnds ? next.line - 1 : next.line };
  });
}

/**
 * The sections of a long log in pages, in their order, each with about `SECTIONS_SIZE` at most. A
 * long text takes the room of the one page of it that shows. Most logs have few sections: one page.
 */
export function sectionPages(sections: LogSection[]): LogSection[][] {
  const pages: LogSection[][] = [[]];
  let size = 0;
  for (const section of sections) {
    const takes = Math.min(sizeOf(section.text), PAGE_SIZE);
    size += takes;
    if (size > SECTIONS_SIZE) {
      pages.push([]);
      size = takes;
    }
    pages.at(-1)?.push(section);
  }
  return pages;
}

/** Every section in one text, each under its title, for a file of the whole log. */
export const joinedSections = (sections: LogSection[]): string =>
  sections.map(({ title, text }) => `--- ${title} ---\n${text}`).join('\n\n');
