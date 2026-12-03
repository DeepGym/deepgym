import { formatDuration } from '@/lib/format';
import { STAMP_SLACK_MS, traceTiming } from '@/lib/timing';
import { stepFailure } from '@/lib/trace';
import type { Trace } from '@/lib/types';
import { cx } from '@/utils/cx';
import { Bar } from './step-axis';
import { SECTION_TITLE } from './styles';

/**
 * Where a step sits in the episode: its measured time as a bar on the episode's whole length,
 * then when it started and ended.
 */
export function StepSpan({ trace, selected }: { trace: Trace; selected: number }) {
  const timing = traceTiming(trace);
  const { start, duration } = timing.steps[selected];
  // The clock time of the start drawn here. It is not always the step's own stamp: a step stamped
  // after its episode ended, or before the action before it did, is drawn where it can have begun.
  const began = new Date(new Date(trace.provenance.started_at).getTime() + start);
  const stamp = new Date(trace.steps[selected].timestamp);
  // How far the stamp is from the start drawn: the section says so, since no record holds that start.
  // A start within the slack of its stamp is the stamp: its clock time is shown, and no more is said.
  const drift = stamp.getTime() - began.getTime();
  const moved = Math.abs(drift) > STAMP_SLACK_MS;
  return (
    <section aria-label="Timing" className="flex flex-col gap-1.5">
      <h2 className={cx('flex items-baseline gap-2', SECTION_TITLE)}>
        Timing
        <span className="text-body-2-medium tabular-nums">{formatDuration(duration)}</span>
      </h2>
      <div aria-hidden className="relative h-2 rounded-full bg-background-secondary-default">
        <Bar timing={timing} position={selected} failed={stepFailure(trace.steps[selected]) !== null} />
      </div>
      <dl className="flex flex-wrap justify-between gap-x-4 text-caption-1-medium text-text-secondary">
        <div
          className="flex gap-1.5"
          title={
            moved
              ? `The trace stamps this step ${stamp.toLocaleString()}. Its measured time does not fit there, so it is drawn where it can have begun, at ${began.toLocaleString()}.`
              : stamp.toLocaleString()
          }
        >
          <dt>Start</dt>
          <dd>
            <span className="text-text-primary tabular-nums">+{formatDuration(start)}</span> at{' '}
            {(moved ? began : stamp).toLocaleTimeString()}
            {moved && ` (stamped ${formatDuration(Math.abs(drift))} ${drift > 0 ? 'later' : 'earlier'})`}
          </dd>
        </div>
        <div className="flex gap-1.5">
          <dt>End</dt>
          <dd className="text-text-primary tabular-nums">+{formatDuration(start + duration)}</dd>
        </div>
      </dl>
    </section>
  );
}
