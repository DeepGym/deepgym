'use client';

import {
  RiArrowLeftSLine,
  RiArrowRightSLine,
  RiPauseLine,
  RiPlayLine,
  RiRestartLine,
} from '@remixicon/react';
import { IconButton } from '@/components/affect/icon-button-clean';
import { Tooltip } from '@/components/affect/tooltip-clean';
import type { Stepper } from '@/lib/use-stepper';

/**
 * Previous, play/pause and next buttons for a stepper, each with a tooltip naming its key. At the
 * last of several steps play is Replay: it starts over from the first. A lone step has no other to
 * go to, so it gets play alone: previous and next could do nothing there. At the first and the
 * last of several steps the button that has nowhere to go is off, and keeps the focus it has.
 */
export function PlayControls({ stepper }: { stepper: Stepper }) {
  const { index, last, playing } = stepper;
  const play =
    last > 0 && index >= last
      ? { label: 'Replay', icon: <RiRestartLine /> }
      : { label: 'Play', icon: <RiPlayLine /> };
  const playPause = {
    ...(playing ? { label: 'Pause', icon: <RiPauseLine /> } : play),
    shortcut: 'Space',
    disabled: false,
    onClick: stepper.togglePlay,
  };
  const controls =
    last > 0
      ? [
          {
            label: 'Previous step',
            shortcut: '←',
            icon: <RiArrowLeftSLine />,
            disabled: index === 0,
            onClick: () => stepper.step(-1),
          },
          playPause,
          {
            label: 'Next step',
            shortcut: '→',
            icon: <RiArrowRightSLine />,
            disabled: index >= last,
            onClick: () => stepper.step(1),
          },
        ]
      : [playPause];
  return controls.map((control) => (
    // A button that goes disabled under the focus drops it to the page, so a step button at its
    // end says it is off with aria-disabled and stays where the focus is. The part dims only a
    // natively disabled button, so this one is dimmed, and kept from the pointer, from around it.
    <span
      key={control.shortcut}
      className={control.disabled ? 'pointer-events-none flex opacity-40' : 'flex'}
    >
      <Tooltip content={control.label} shortcut={control.shortcut}>
        <IconButton
          variant="secondary"
          icon={control.icon}
          label={control.label}
          // The tooltip names the button and its key, so the browser's own title is left out.
          title=""
          aria-disabled={control.disabled || undefined}
          // Pressed with a key at an end, it steps nowhere: the stepper keeps to the steps there are.
          onClick={control.onClick}
        />
      </Tooltip>
    </span>
  ));
}
