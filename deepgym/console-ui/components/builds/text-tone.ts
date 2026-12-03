/** The text styles the build pages name, so each is spelled once. */

/** Small text beside the point: when a session started, an exit code, where the gate ran. */
export const QUIET_TEXT = 'text-caption-1-regular text-text-tertiary';

/**
 * A color or a size for `ExpandableText`, which paints its text primary at body size and has no
 * prop for another: each of these reaches the paragraph inside it through `className`. They go
 * when that part takes a tone of its own.
 */
export const TEXT_TONE = {
  secondary: '[&>p]:text-text-secondary',
  tertiary: '[&>p]:text-text-tertiary',
  fail: '[&>p]:text-verdict-fail',
  caption: '[&>p]:text-caption-1-regular',
} as const;
