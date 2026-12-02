'use client';

import { useState } from 'react';
import { Checkbox } from 'react-aria-components';
import { Chip } from '@/components/base/badges/chip';
import { CheckboxGlyph } from '@/components/base/checkbox/checkbox-glyph';
import { Kbd } from '@/components/base/kbd/kbd';
import { CodeBlock } from '@/components/primitives/code-block';
import { ThinkingTrace } from '@/components/primitives/thinking-trace';
import { actionPoint, describeAction } from '@/components/replay/describe-action';
import { PlayControls } from '@/components/replay/play-controls';
import { ScreenshotViewer } from '@/components/replay/screenshot-viewer';
import { StepTimeline } from '@/components/replay/step-timeline';
import { Card } from '@/components/ui/card';
import { ScoreChip, VerdictBadge } from '@/components/ui/status-badge';
import { formatScore } from '@/lib/format';
import { stepTone } from '@/lib/timeline';
import type { EpisodeDetail } from '@/lib/types';
import { useStepper } from '@/lib/use-stepper';

/** Step-by-step replay: a timeline of steps, then the screenshot, observation text, action taken and its reward. */
export function EpisodeReplay({ episode }: { episode: EpisodeDetail }) {
  const stepper = useStepper(episode.frames.length);
  const { index, last, select } = stepper;
  const [follow, setFollow] = useState(true);
  const frame = episode.frames[index];
  const marks = episode.frames.map((item, step) => ({
    key: String(item.index),
    label: String(step),
    title: `Step ${step}: ${describeAction(item.action)}${item.reward === null ? '' : `, reward ${formatScore(item.reward)}`}`,
    tone: stepTone(episode.frames, step, episode.passed),
  }));

  if (!frame) return <p className="text-body-regular text-text-tertiary">This episode has no frames.</p>;
  // Episodes without a desktop have no screenshots; their observation takes the screenshot's place.
  const screenshots = episode.frames.some((item) => item.has_screenshot);
  const observation = (
    <CodeBlock code={frame.content || '(no output)'} filename={`observation ${index}`} wrap plain />
  );

  return (
    <div className="flex min-w-0 flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <PlayControls stepper={stepper} />
        <StepTimeline marks={marks} index={index} onSelect={select} follow={follow} />
        <span className="font-mono text-caption-1-medium text-text-secondary tabular-nums">
          {index}/{last}
        </span>
      </div>
      <div className="-mt-2 flex flex-wrap items-center gap-x-4 gap-y-2">
        <Checkbox
          isSelected={follow}
          onChange={setFollow}
          className="flex cursor-pointer items-center gap-1.5 text-caption-1-medium text-text-secondary outline-none"
        >
          {(state) => (
            <>
              <CheckboxGlyph size="sm" state={state} />
              Auto-scroll
            </>
          )}
        </Checkbox>
        <span className="hidden items-center gap-1 text-caption-1-medium text-text-tertiary md:flex">
          <Kbd>←</Kbd>
          <Kbd>→</Kbd> step <Kbd>space</Kbd> play
        </span>
      </div>
      <div className="grid gap-4 2xl:grid-cols-[minmax(0,1fr)_20rem]">
        {screenshots ? (
          <ScreenshotViewer
            path={frame.has_screenshot ? `/episodes/${episode.id}/frames/${frame.index}/screenshot` : null}
            alt={`Screen at step ${frame.index}`}
            point={actionPoint(frame.action)}
          />
        ) : (
          observation
        )}
        <div className="flex min-w-0 flex-col gap-3">
          <Card title="Action">
            <p className="font-mono text-body-2-medium break-words text-text-primary">
              {describeAction(frame.action)}
            </p>
            <div className="mt-2 flex flex-wrap items-center gap-1.5 text-caption-1-medium text-text-tertiary">
              {frame.reward !== null && (
                <>
                  reward <ScoreChip score={frame.reward} />
                </>
              )}
              {frame.done && (
                <Chip variant="caption" color="neutral">
                  done
                </Chip>
              )}
            </div>
          </Card>
          <ThinkingTrace
            label={`Ran ${episode.steps} steps`}
            rows={episode.frames.map((item) => ({
              key: String(item.index),
              primary: describeAction(item.action),
              secondary: item.reward === null ? undefined : formatScore(item.reward),
            }))}
            selected={index}
            onSelect={select}
            follow={follow}
          />
          {episode.result && (
            <Card title="Final score">
              <div className="flex items-center gap-3">
                <span className="font-mono text-title-2-semibold text-text-primary">
                  {formatScore(episode.score)}
                </span>
                <VerdictBadge verdict={episode} />
              </div>
              {episode.result.output && (
                <p className="mt-1.5 text-body-2-regular text-text-secondary">{episode.result.output}</p>
              )}
            </Card>
          )}
        </div>
      </div>
      {screenshots && observation}
    </div>
  );
}
