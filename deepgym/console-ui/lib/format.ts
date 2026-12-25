/** Display helpers shared by tables and detail views. */

import type { Usage } from './types';

const relative = new Intl.RelativeTimeFormat('en', { numeric: 'auto', style: 'short' });
const STEPS: [Intl.RelativeTimeFormatUnit, number][] = [
  ['day', 86_400],
  ['hour', 3_600],
  ['minute', 60],
];

/** "3 min. ago" style relative time for an ISO timestamp. */
export function timeAgo(iso: string, now = Date.now()): string {
  const seconds = (new Date(iso).getTime() - now) / 1000;
  for (const [unit, size] of STEPS) {
    if (Math.abs(seconds) >= size) return relative.format(Math.round(seconds / size), unit);
  }
  return 'just now';
}

/** Compact duration: 840ms, 3.2s, 4m 05s. Rounded before it is split, so it never reads "60.0s" or "4m 60s". */
export function formatDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return '-';
  if (ms < 999.5) return `${Math.round(ms)}ms`;
  if (ms < 59_950) return `${(ms / 1000).toFixed(1)}s`;
  const seconds = Math.round(ms / 1000);
  return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, '0')}s`;
}

/** How far below 1 full marks can land when a verifier adds decimal weights: 0.7 + 0.2 + 0.1. */
const ROUNDING_ERROR = 1e-9;

/** Score with two decimals, or a dash when unknown. One short of full marks never rounds up to "1.00". */
export function formatScore(score: number | null | undefined): string {
  if (score === null || score === undefined) return '-';
  return (score < 1 - ROUNDING_ERROR ? Math.min(score, 0.99) : score).toFixed(2);
}

/**
 * A fraction in [0, 1] as a whole percent, or a dash when unknown. A fraction that is not quite 0
 * or 1 never rounds to "0%" or "100%", which would say that none or all did: it reads "<1%" or ">99%".
 */
export function formatPercent(fraction: number | null): string {
  if (fraction === null) return '-';
  const percent = Math.round(fraction * 100);
  if (percent === 0 && fraction > 0) return '<1%';
  if (percent === 100 && fraction < 1) return '>99%';
  return `${percent}%`;
}

const cents = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' });
const subCent = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  maximumSignificantDigits: 2,
});

/** Cost in US dollars, keeping the digits of a cost below a cent; a dash when it was not recorded. */
export function formatCost(usd: number | null | undefined): string {
  if (usd === null || usd === undefined) return '-';
  return (usd > 0 && usd < 0.01 ? subCent : cents).format(usd);
}

const whole = new Intl.NumberFormat('en-US');

/** A count in full, its thousands set apart: 12,345. */
export const formatCount = (count: number): string => whole.format(count);

/** A file size in decimal units: "812 B", "24.4 kB", "1.3 MB". */
export function formatBytes(bytes: number): string {
  if (bytes < 1e3) return `${bytes} B`;
  // From 999 950 bytes up, one decimal of kB would round to "1000.0 kB".
  return bytes < 999_950 ? `${(bytes / 1e3).toFixed(1)} kB` : `${(bytes / 1e6).toFixed(1)} MB`;
}

const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });

/** Token count, compact above a thousand (12.3K, 1.3M); a dash when it was not recorded. */
export function formatTokens(tokens: number | null | undefined): string {
  return tokens === null || tokens === undefined ? '-' : compact.format(tokens);
}

/** Every token that went in: fresh input, and what was read from and written to the cache. */
export const inputTokens = (usage: Usage): number =>
  usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens;

/** Every token billed: the disjoint categories summed (reasoning is part of output); null when not recorded. */
export function totalTokens(usage: Usage | null | undefined): number | null {
  return usage ? inputTokens(usage) + usage.output_tokens : null;
}

/** A count with its noun, in the singular for exactly one: "1 run", "0 runs", "1,200 runs". */
export const plural = (count: number, noun: string): string =>
  `${formatCount(count)} ${noun}${count === 1 ? '' : 's'}`;

/**
 * Counts in words, e.g. "25 pass, 1 inconclusive, 5 skipped": every key of `words` that occurs in
 * `keys`, in the order of `words`, with how often it occurs.
 */
export function tally<K extends string>(keys: K[], words: Record<K, string>): string {
  const counts = Object.groupBy(keys, (key) => key);
  return (Object.keys(words) as K[])
    .flatMap((key) => (counts[key]?.length ? [`${formatCount(counts[key].length)} ${words[key]}`] : []))
    .join(', ');
}

/** The first line of a text that says something. */
export function firstLine(text: string): string {
  return text.trim().split('\n')[0].trim();
}

/** A snake_case name in words, in sentence case: "gate_passed" reads "Gate passed". */
export function sentenceWords(name: string): string {
  const words = name.replaceAll('_', ' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** Case-insensitive match of `query` against any of `fields`. */
export function matches(query: string, ...fields: (string | undefined)[]): boolean {
  const needle = query.trim().toLowerCase();
  return !needle || fields.some((field) => field?.toLowerCase().includes(needle));
}
