'use client';

import { RiInformationLine } from '@remixicon/react';
import type { ReactNode } from 'react';
import { Button, Tooltip, TooltipTrigger } from 'react-aria-components';

interface InfoTipProps {
  /** What the tip explains, for the trigger's accessible name ("About <label>"). */
  label: string;
  children: ReactNode;
}

/** Small info icon that explains `label` in a tooltip, on hover or keyboard focus. */
export function InfoTip({ label, children }: InfoTipProps) {
  return (
    <TooltipTrigger delay={300}>
      <Button
        aria-label={`About ${label}`}
        className="inline-flex cursor-help rounded-full text-foreground-icon-tertiary outline-none hover:text-text-secondary focus-visible:ring-2 focus-visible:ring-border-focus-ring"
      >
        <RiInformationLine aria-hidden className="size-3.5" />
      </Button>
      <Tooltip
        offset={6}
        className="max-w-64 rounded-xl border border-separator-border bg-background-primary-default px-2.5 py-1.5 text-start text-caption-1-medium font-normal normal-case text-text-secondary shadow-lg"
      >
        {children}
      </Tooltip>
    </TooltipTrigger>
  );
}
