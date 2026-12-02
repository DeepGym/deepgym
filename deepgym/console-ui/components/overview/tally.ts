/**
 * Counts in words, e.g. "25 pass, 1 inconclusive, 5 skipped": every key of `words` that occurs in
 * `keys`, in the order of `words`, with how often it occurs.
 */
export function tally<K extends string>(keys: K[], words: Record<K, string>): string {
  const counts = Object.groupBy(keys, (key) => key);
  return (Object.keys(words) as K[])
    .flatMap((key) => (counts[key]?.length ? [`${counts[key].length} ${words[key]}`] : []))
    .join(', ');
}
