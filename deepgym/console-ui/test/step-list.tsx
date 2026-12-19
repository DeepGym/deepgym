/** The step list as the trace page wires it, and how a test reads its rows. */

import { useState } from 'react';
import { StepList, type StepsView } from '@/components/traces/step-list';
import type { TraceDetail } from '@/lib/types';
import { useStepper } from '@/lib/use-stepper';

interface HarnessProps {
  trace: TraceDetail;
  onShowGrade?: () => void;
  /** The kind the URL names when the page opens. */
  kind?: string | null;
  /** The view the URL names when the page opens. */
  view?: StepsView;
}

/**
 * The list as the page wires it: a real stepper, so its keys and the list's work together, and
 * the picked kind and the view kept outside the list, where the page keeps them in the URL.
 */
export function Harness({
  trace,
  onShowGrade = () => {},
  kind: asked = null,
  view: opened = 'list',
}: HarnessProps) {
  const stepper = useStepper(trace.trace.steps.length);
  const [kind, setKind] = useState(asked);
  const [view, setView] = useState(opened);
  return (
    <StepList
      detail={trace}
      stepper={stepper}
      onShowGrade={onShowGrade}
      kind={kind}
      onKindChange={setKind}
      view={view}
      onViewChange={setView}
      stepBeside={false}
      className="h-96"
    />
  );
}

/** The list on the page. A tab beside it can list the steps too, and those rows are not the list's. */
const LIST = 'section[aria-label="Steps"]';

export const rows = () => [...document.querySelectorAll<HTMLElement>(`${LIST} [data-step]`)];
export const row = (index: number) => document.querySelector<HTMLElement>(`${LIST} [data-step="${index}"]`);
export const selectedStep = () =>
  document.querySelector(`${LIST} button[aria-current="step"]`)?.getAttribute('data-step');
export const text = () => document.querySelector(LIST)?.textContent ?? '';
/** All the list shows of step `index`: its row, and what the row opens to while it is selected. */
export const item = (index: number) => row(index)?.closest('li')?.textContent ?? '';
/** The chips that pick out a kind of step, each a button pressed while its kind is picked. */
export const kindChips = () => [
  ...document.querySelectorAll<HTMLElement>(`${LIST} fieldset[aria-label="Kind of step to pick out"] button`),
];
/** The kind chip whose label (its count follows it) starts with `label`. */
export const kindChip = (label: string) => kindChips().find((chip) => chip.textContent?.startsWith(label));
