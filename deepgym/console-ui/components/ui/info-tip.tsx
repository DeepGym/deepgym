'use client';

import { RiInformationLine } from '@remixicon/react';
import type { ReactNode } from 'react';
import { IconButton } from '@/components/affect/icon-button-clean';
import { Tooltip } from '@/components/affect/tooltip-clean';

interface InfoTipProps {
  /** What the tip explains, for the trigger's accessible name ("About <label>"). */
  label: string;
  children: ReactNode;
}

/** Small info button that explains `label` in a tooltip, on hover or keyboard focus. */
export function InfoTip({ label, children }: InfoTipProps) {
  return (
    <Tooltip content={children} delay={300}>
      <IconButton size="sm" icon={<RiInformationLine />} label={`About ${label}`} title="" />
    </Tooltip>
  );
}
