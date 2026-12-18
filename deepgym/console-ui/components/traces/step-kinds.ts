/** The choice that picks no kind out. */
export const ALL_KINDS = 'all';
/** The choice that picks out every step that failed, whatever it did. */
const FAILED = 'failed';
const NO_STEPS: ReadonlySet<number> = new Set();

/**
 * What the kind picker of a step list offers, and what a picked kind does to the list. `kinds` is
 * each step's kind (null for a step no kind picks out), `labels` what each kind is called in the
 * order they are offered, and `failed` holds the positions of the steps that failed. `kind` is the
 * kind the page keeps: null, or a kind this episode lacks, picks none out.
 */
export function kindFilter(
  kinds: (string | null)[],
  labels: Record<string, string>,
  failed: ReadonlySet<number>,
  kind: string | null,
) {
  /** The positions of the steps of a kind. */
  const positionsOf = (value: string): number[] =>
    kinds.flatMap((own, position) =>
      (value === FAILED ? failed.has(position) : own === value) ? [position] : [],
    );
  // Only the kinds this episode has, each with how many steps are of it.
  const choices = [
    ...Object.entries(labels).map(([value, label]) => ({
      value,
      label,
      count: kinds.filter((own) => own === value).length,
    })),
    { value: FAILED, label: 'Failed', count: failed.size },
  ].filter((choice) => choice.count > 0);
  // One kind to pick would pick every step, and a kind from another trace's link picks none here.
  const picked = (choices.length > 1 && choices.find((choice) => choice.value === kind)?.value) || ALL_KINDS;
  /** The positions a picked kind leaves out. */
  const dimmed =
    picked === ALL_KINDS ? NO_STEPS : new Set(kinds.keys()).difference(new Set(positionsOf(picked)));
  return { choices, picked, dimmed, positionsOf };
}
