import type { ReactNode } from 'react';
import { formatDuration } from '@/lib/format';
import { axisTicks, share, type TraceTiming, tickLabel } from '@/lib/timing';
import { cx } from '@/utils/cx';

/** Measured time is a solid bar. */
export const MEASURED = 'rounded-full bg-chart-1';
/** Time nothing measured is hatched, so it never reads as a solid, measured bar. */
const NOT_MEASURED = 'rounded-full bg-hatch';
/** The measured time of a step that failed is as solid as any measured time, in the fail color. */
const FAILED = 'rounded-full bg-verdict-fail-solid';
/** A hairline at each mark of the axis. */
const GRID = 'bg-[linear-gradient(to_right,var(--color-separator-border)_1px,transparent_1px)]';
/** The axis ends before its line does: the room after it holds the episode's length. */
const AXIS_TRACK = 'relative me-14 min-w-0 flex-1';
/** How wide that room is (the me-14 above), for what is laid out in it by hand. */
const AFTER_AXIS_WIDTH = '3.5rem';
const ON_AXIS = 'absolute top-1/2 h-2 -translate-y-1/2';

interface BarProps {
  timing: TraceTiming;
  /** The position of the step to draw. */
  position: number;
  failed: boolean;
  /**
   * Draw the bar at its true width, however thin. On a line of many steps a sliver for each quick
   * action would add up to more measured time than there was; a step drawn alone keeps a sliver,
   * so an instant action still shows where it happened.
   */
  toScale?: boolean;
}

/** A step on an axis as long as its episode: a bar for its measured time, red when the step failed. */
export function Bar({ timing, position, failed, toScale = false }: BarProps) {
  const step = timing.steps[position];
  return (
    <span
      data-bar
      className={cx(ON_AXIS, failed ? FAILED : MEASURED, !toScale && 'min-w-0.5')}
      // The sliver of an action at the very end stays inside the axis.
      style={{
        left: `min(${share(step.start, timing.total)}, calc(100% - 2px))`,
        width: share(step.duration, timing.total),
      }}
    />
  );
}

/** One line of the axis, with a hairline at each of its marks. */
function Line({ timing, ticks, children }: { timing: TraceTiming; ticks: number[]; children: ReactNode }) {
  return (
    <span className="flex h-5">
      <span
        className={cx(AXIS_TRACK, GRID)}
        style={{ backgroundSize: `${share(ticks[1] ?? timing.total, timing.total)} 100%` }}
      >
        {children}
      </span>
    </span>
  );
}

/**
 * How wide the room for the words of the `nth` mark is. It runs up to the next mark as round as it
 * (one mark on for an odd mark, two for every second one, four for every fourth), or up to the
 * last mark where that is nearer. The last mark has the room after the axis, so it always has its
 * words, and no mark's room runs past the line.
 */
function room(ticks: number[], nth: number, total: number): string {
  const last = ticks.length - 1;
  if (nth === last) return `calc(100% - ${share(ticks[nth], total)} + ${AFTER_AXIS_WIDTH})`;
  // The largest power of two that divides the mark's number: how many marks on the next as round is.
  const toNextAsRound = nth & -nth;
  return share(Math.min(toNextAsRound, last - nth) * ticks[1], total);
}

function Swatch({ className, label }: { className: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className={cx('h-2 w-4', className)} />
      {label}
    </span>
  );
}

interface EpisodeAxisProps {
  timing: TraceTiming;
  /** The positions of the steps that failed. */
  failed: ReadonlySet<number>;
}

/**
 * The whole episode on one time axis: a solid bar for the measured time of each action, red when
 * the step failed, on a hatched line for the time nothing measured, with the key to them over it
 * and the episode's length after its end. A trace with no end event is drawn up to its last
 * action: nothing records the time since. It is a picture of numbers the tab gives in words.
 */
export function EpisodeAxis({ timing, failed }: EpisodeAxisProps) {
  const ticks = axisTicks(timing.total);
  return (
    <div
      role="img"
      aria-label={`The episode on one time axis: ${formatDuration(timing.measured)} measured in actions, ${formatDuration(timing.unmeasured)} not measured`}
      className="flex flex-col text-caption-1-medium text-text-tertiary"
    >
      <span className="flex flex-wrap items-center gap-x-3 pb-1">
        <Swatch className={MEASURED} label="measured" />
        {failed.size > 0 && <Swatch className={FAILED} label="failed" />}
        <Swatch className={NOT_MEASURED} label="not measured" />
      </span>
      <Line timing={timing} ticks={ticks}>
        {ticks.map((tick, nth) => (
          // The room a mark's words have: a mark keeps its hairline but drops its words where
          // they would not fit in it, so where marks crowd the ones between go quiet first.
          <span
            key={tick}
            data-mark
            className="@container absolute inset-y-0"
            style={{ left: share(tick, timing.total), width: room(ticks, nth, timing.total) }}
          >
            <span
              className={cx(
                'absolute top-1/2 -translate-y-1/2 whitespace-nowrap ps-1 text-caption-2-medium tabular-nums',
                // The 0 always fits.
                nth > 0 && '@max-[2.75rem]:hidden',
              )}
            >
              {tickLabel(tick)}
            </span>
          </span>
        ))}
      </Line>
      <Line timing={timing} ticks={ticks}>
        <span className={cx(ON_AXIS, NOT_MEASURED, 'inset-x-0')} />
        {timing.steps.map((step, position) => (
          <Bar key={step.index} timing={timing} position={position} failed={failed.has(position)} toScale />
        ))}
        <span className="absolute top-1/2 left-full ms-1.5 -translate-y-1/2 whitespace-nowrap text-text-secondary tabular-nums">
          {formatDuration(timing.total)}
        </span>
      </Line>
    </div>
  );
}
