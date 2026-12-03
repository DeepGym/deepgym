import { afterEach, expect, test } from 'bun:test';
import { act } from 'react';
import { useStepper } from '@/lib/use-stepper';
import { cleanup, click, render } from '@/test/dom';
import { PlayControls } from './play-controls';

afterEach(cleanup);

/** The controls on a real stepper of three steps, with the step it is on beside them. */
function Controls() {
  const stepper = useStepper(3);
  return (
    <>
      <output>{stepper.index}</output>
      <PlayControls stepper={stepper} />
    </>
  );
}

const control = (label: string) => document.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`);
const step = () => document.querySelector('output')?.textContent;
/** How a control stands: off natively (which would drop the focus), off in name only, or on. */
const state = (label: string) =>
  control(label)?.disabled ? 'disabled' : (control(label)?.getAttribute('aria-disabled') ?? 'on');

test('a step button at its end says it is off and keeps the focus: it is never disabled natively', async () => {
  await render(<Controls />);
  expect([state('Previous step'), state('Play'), state('Next step')]).toEqual(['true', 'on', 'on']);

  // In act: the focus opens the button's tooltip.
  await act(async () => control('Next step')?.focus());
  await click(control('Next step'));
  await click(control('Next step'));
  expect(step()).toBe('2');
  // A button that goes disabled under the focus drops it to the page, and the reader's place with it.
  expect(state('Next step')).toBe('true');
  expect(document.activeElement).toBe(control('Next step'));
  expect(state('Previous step')).toBe('on');

  // Past the end there is nothing to step to.
  await click(control('Next step'));
  expect(step()).toBe('2');
});
