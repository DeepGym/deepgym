'use client';

import { useState } from 'react';
import { SegmentedControl } from '@/components/affect/segmented-control-clean';
import { describeAction } from '@/components/replay/describe-action';
import { ScreenshotViewer } from '@/components/replay/screenshot-viewer';
import { useScreenshot } from '@/components/replay/use-screenshot';
import { screenshotPath, stepShots } from '@/lib/trace';
import type { TraceDetail } from '@/lib/types';
import type { Stepper } from '@/lib/use-stepper';
import { cx } from '@/utils/cx';
import { Filmstrip } from './filmstrip';
import { ScoredState } from './scored-state';
import { NOTE } from './styles';

/** The screen a step left, or the one it acted on. */
type Side = 'after' | 'before';

/**
 * The tallest the frame may be, so the filmstrip under it stays in view: the height of the pane
 * the tab is in (100cqh: the page makes the split a size container; stacked there is none, and the
 * unit falls back to the window's height) less the 13.5rem of this tab around the frame: the
 * panel's padding, the line above the frame, the filmstrip, the gaps between them and the heading
 * of the section below, which shows there is more to scroll to. On a very short window the frame
 * keeps a readable height and the tab scrolls.
 */
const FRAME_MAX_HEIGHT = 'max(12rem, calc(100cqh - 13.5rem))';

/**
 * The screen of the selected step, as large as the pane allows: the one the step left, with what
 * it did drawn where it happened, or the one it acted on, by the toggle over the frame. Under the
 * frame, every screen as a filmstrip, then what the final verifier graded. The step list beside
 * the tab is what moves through the steps: the tab has no controls of its own for that.
 */
export function ScreenTab({ detail, stepper }: { detail: TraceDetail; stepper: Stepper }) {
  const { trace } = detail;
  const [chosen, setChosen] = useState<Side>('after');
  const position = stepper.index;
  const step = trace.steps.at(position);
  // Frame f is the screen step f left, so the step at `position` acted on frame `position`.
  const hasBefore = screenshotPath(trace, position) !== null;
  const hasAfter = screenshotPath(trace, position + 1) !== null;
  // A step with one screen shows that one; a trace with no steps has only its start, a "before".
  const side: Side = hasBefore && hasAfter ? chosen : hasAfter ? 'after' : 'before';
  const frame = side === 'after' ? position + 1 : position;
  const shots = stepShots(trace);
  // The frames either side of the one shown are fetched ahead, so a step either way shows at once.
  useScreenshot(screenshotPath(trace, frame - 1));
  useScreenshot(screenshotPath(trace, frame + 1));

  return (
    <div className="flex flex-col gap-4">
      {/* One group: which screen this is, the frame, then every screen. */}
      <div className="flex flex-col gap-2">
        <div className="flex min-h-7 flex-wrap items-center gap-x-2 gap-y-1">
          {step ? (
            <>
              <span className="shrink-0 text-body-2-medium text-text-primary">Step {step.index}</span>
              {/* One line, so the frame stays put from step to step; its title holds the line uncut. */}
              <span title={describeAction(step.action)} className={cx('min-w-0 flex-1 truncate', NOTE)}>
                {describeAction(step.action)}
              </span>
              {hasBefore && hasAfter ? (
                <SegmentedControl<Side>
                  aria-label="Screen shown"
                  variant="buttons"
                  size="sm"
                  options={[
                    { value: 'after', label: 'After' },
                    { value: 'before', label: 'Before' },
                  ]}
                  value={side}
                  onChange={setChosen}
                />
              ) : (
                // The screen after is what a reader expects: only the one before, up in its place,
                // needs words. With neither, the frame says there is none.
                hasBefore && <span className={NOTE}>The screen before it: none was taken after.</span>
              )}
            </>
          ) : (
            <span className="text-body-2-medium text-text-primary">Screen at the start</span>
          )}
        </div>
        <ScreenshotViewer
          path={screenshotPath(trace, frame)}
          alt={step ? `Screen ${side} step ${step.index}` : 'Screen at the start'}
          action={step?.action ?? null}
          maxHeight={FRAME_MAX_HEIGHT}
        />
        {/* A trace with only its start screen has no step's screen to line up. */}
        {shots.some(Boolean) && (
          <Filmstrip
            steps={trace.steps}
            shots={shots}
            selected={position}
            // A thumb is the screen its step left, so picking one shows that screen.
            onSelect={(picked) => {
              stepper.select(picked);
              setChosen('after');
            }}
          />
        )}
      </div>
      <ScoredState detail={detail} />
    </div>
  );
}
