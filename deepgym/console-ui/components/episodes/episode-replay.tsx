'use client';

import { useState } from 'react';
import { Badge } from '@/components/affect/badge-clean';
import { Checkbox } from '@/components/affect/checkbox-clean';
import { CodeBlock } from '@/components/affect/code-block-clean';
import { ThinkingTrace } from '@/components/primitives/thinking-trace';
import { actionPoint, describeAction } from '@/components/replay/describe-action';
import { PlayControls } from '@/components/replay/play-controls';
import { ScreenshotViewer } from '@/components/replay/screenshot-viewer';
import { StepTimeline } from '@/components/replay/step-timeline';
import { Card } from '@/components/ui/card';
import { VerdictBadge } from '@/components/ui/status-badge';
import { formatScore, plural } from '@/lib/format';
import { stepTone } from '@/lib/timeline';
import type { EpisodeDetail } from '@/lib/types';
import { useStepper } from '@/lib/use-stepper';

/**
 * The number the trace gives the step each frame replays, and how many steps it has. A frame
 * holds what the agent saw and the action it then took, one for each action the session applied,
 * in order: a rejected action has none, so past one a frame's position is not its step's number.
 * Without a trace whose applied steps the frames match, the position is all there is to go by.
 */
function stepNumbers({ frames, trace, steps }: EpisodeDetail): { numbers: number[]; total: number } {
  const applied = trace?.steps.filter((step) => step.applied).map((step) => step.index) ?? [];
  const matched = trace && applied.length === frames.filter((frame) => frame.action).length;
  return {
    numbers: frames.map((_, position) => (matched ? applied[position] : undefined) ?? position + 1),
    total: matched ? trace.steps.length : steps,
  };
}

/**
 * Step-by-step replay: the controls and a timeline of steps, then the step that is shown. With a
 * desktop that is the screen, with the action, the steps and the final score beside it and the
 * observation text under it. Without one the observation takes the screen's place and the action
 * follows it.
 */
export function EpisodeReplay({ episode }: { episode: EpisodeDetail }) {
  const stepper = useStepper(episode.frames.length);
  const { index, select } = stepper;
  const [follow, setFollow] = useState(true);
  const frame = episode.frames[index];
  // The frame after the last action has no action, and no step number.
  const { numbers, total } = stepNumbers(episode);
  const marks = episode.frames.map((item, position) => ({
    key: String(item.index),
    label: item.action ? String(numbers[position]) : 'end',
    title: item.action
      ? `Step ${numbers[position]}: ${describeAction(item.action)}${item.reward === null ? '' : `, reward ${formatScore(item.reward)}`}`
      : describeAction(null),
    tone: stepTone(episode.frames, position, episode.passed),
  }));

  if (!frame) return <p className="text-body-regular text-text-tertiary">This episode has no frames.</p>;
  // Episodes without a desktop have no screenshots; their observation takes the screenshot's place.
  const screenshots = episode.frames.some((item) => item.has_screenshot);
  /** What the frame shown is: the state its step acted on, or the one the episode ended with. */
  const seen = frame.action ? `before step ${numbers[index]}` : 'at the end';
  const observation = (
    <CodeBlock code={frame.content || '(no output)'} filename={`observation ${seen}`} wrap showLineNumbers />
  );

  const action = (
    <Card title="Action">
      <p className="font-mono text-body-2-medium break-words text-text-primary">
        {describeAction(frame.action)}
      </p>
      {/* A step that no step verifier graded has no reward: nothing stands in for it, never a 0. */}
      {(frame.reward !== null || frame.done) && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-caption-1-medium text-text-tertiary">
          {/* A step's reward is a number to read: most steps of a passing episode earn 0. */}
          {frame.reward !== null && (
            <>
              reward <span className="text-text-primary tabular-nums">{formatScore(frame.reward)}</span>
            </>
          )}
          {frame.done && <Badge>done</Badge>}
        </div>
      )}
    </Card>
  );

  return (
    <div className="@container flex min-w-0 flex-col gap-4">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-3">
        <PlayControls stepper={stepper} />
        {/*
          A narrow replay gives the steps a row of their own: beside the buttons two would fit.
          `min-w-0` keeps a long episode in its row: the steps scroll inside their track.
        */}
        <div className="order-last flex min-w-0 basis-full @min-[36rem]:order-none @min-[36rem]:flex-1 @min-[36rem]:basis-0">
          <StepTimeline marks={marks} index={index} onSelect={select} follow={follow} />
        </div>
        <span className="ms-auto text-caption-1-medium text-text-secondary tabular-nums @min-[36rem]:ms-0">
          {frame.action ? `Step ${numbers[index]} of ${total}` : 'End'}
        </span>
        <Checkbox
          label="Auto-scroll"
          checked={follow}
          onChange={(event) => setFollow(event.target.checked)}
        />
      </div>
      {/*
        The steps sit beside the screen once the replay itself is wide enough, whatever the window
        is. Each side is as tall as what it holds: a short observation is not stretched to the steps.
      */}
      <div className="grid items-start gap-4 @min-[52rem]:grid-cols-[minmax(0,1fr)_20rem]">
        {screenshots ? (
          <ScreenshotViewer
            path={frame.has_screenshot ? `/episodes/${episode.id}/frames/${frame.index}/screenshot` : null}
            alt={`Screen ${seen}`}
            point={actionPoint(frame.action)}
          />
        ) : (
          // Without a screen the step reads top to bottom: what the agent saw, then what it did.
          <div className="flex min-w-0 flex-col gap-3">
            {observation}
            {action}
          </div>
        )}
        <div className="flex min-w-0 flex-col gap-3">
          {screenshots && action}
          <ThinkingTrace
            label={`Ran ${plural(episode.steps, 'step')}`}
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
                <span className="text-stat-value text-text-primary">{formatScore(episode.score)}</span>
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
