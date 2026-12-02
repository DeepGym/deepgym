'use client';

import { RiArrowLeftSLine, RiArrowRightSLine, RiPauseLine, RiPlayLine } from '@remixicon/react';
import { Focusable } from 'react-aria-components';
import { Button } from '@/components/base/buttons/button';
import { Kbd } from '@/components/base/kbd/kbd';
import { Tooltip, TooltipTrigger } from '@/components/base/tooltip/tooltip';
import type { Stepper } from '@/lib/use-stepper';

/** Previous, play/pause and next buttons for a stepper, each with a tooltip naming its key. */
export function PlayControls({ stepper }: { stepper: Stepper }) {
  const { index, last, playing } = stepper;
  const controls = [
    {
      label: 'Previous step',
      key: '←',
      icon: RiArrowLeftSLine,
      disabled: index === 0,
      onClick: () => stepper.step(-1),
    },
    {
      label: playing ? 'Pause' : 'Play',
      key: 'space',
      icon: playing ? RiPauseLine : RiPlayLine,
      disabled: false,
      onClick: stepper.togglePlay,
    },
    {
      label: 'Next step',
      key: '→',
      icon: RiArrowRightSLine,
      disabled: index >= last,
      onClick: () => stepper.step(1),
    },
  ];
  return controls.map((control) => (
    <TooltipTrigger key={control.key}>
      <Focusable>
        <Button
          size="small"
          variant="secondary"
          iconOnly
          leadingIcon={control.icon}
          aria-label={control.label}
          // aria-disabled, not disabled: it stays focusable for its tooltip; stepping past an end is a no-op.
          aria-disabled={control.disabled}
          onClick={control.onClick}
        />
      </Focusable>
      <Tooltip>
        {control.label} <Kbd>{control.key}</Kbd>
      </Tooltip>
    </TooltipTrigger>
  ));
}
