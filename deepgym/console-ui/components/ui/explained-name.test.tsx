import { afterEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { button, cleanup, click, press, render } from '@/test/dom';
import { tipOnFocus } from '@/test/glossary';
import { ExplainedName } from './explained-name';

afterEach(cleanup);

const tip = () => document.querySelector('[role="tooltip"]')?.textContent;

const WORDS = 'an empty answer earns nothing';

test('keyboard focus opens what a name means, under the name itself, and Escape closes it', async () => {
  await render(<ExplainedName name="empty_fails" words={WORDS} />);

  expect(button('empty_fails')?.className).toContain('font-mono');
  expect(await tipOnFocus('empty_fails')).toBe(`empty_fails: ${WORDS}`);

  await act(async () => button('empty_fails')?.focus());
  await press('Escape');
  expect(tip()).toBeUndefined();
});

test('a tap opens it, as a touch screen has no hover or focus ring, and a press anywhere else closes it', async () => {
  await render(
    <>
      <ExplainedName name="empty_fails" words={WORDS} />
      <p>elsewhere</p>
    </>,
  );
  const name = button('empty_fails');
  await act(async () =>
    name?.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, pointerType: 'touch' })),
  );
  await click(name);
  expect(tip()).toBe(`empty_fails: ${WORDS}`);

  const elsewhere = document.querySelector('p');
  await act(async () => elsewhere?.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })));
  expect(tip()).toBeUndefined();
});

test('pressing a name never runs the action of the row it is in', async () => {
  const action = jest.fn();
  await render(
    // biome-ignore lint/a11y/noStaticElementInteractions: a stand-in for a table row that opens on a press.
    // biome-ignore lint/a11y/useKeyWithClickEvents: as above.
    <div onClick={action}>
      <ExplainedName name="empty_fails" words={WORDS} />
    </div>,
  );
  await click(button('empty_fails'));

  expect(tip()).toBe(`empty_fails: ${WORDS}`);
  expect(action).not.toHaveBeenCalled();
});

test('a name without words is the name alone: no control, no tip, and whole on hover only where it is cut', async () => {
  const { container } = await render(
    <>
      <ExplainedName name="my_verifier_said_no" words={undefined} />
      <ExplainedName name="cut_name" words={undefined} cut />
    </>,
  );

  expect(container.querySelector('button')).toBeNull();
  const [whole, cut] = container.querySelectorAll('span');
  expect([whole.textContent, whole.getAttribute('title')]).toEqual(['my_verifier_said_no', null]);
  expect([cut.textContent, cut.getAttribute('title')]).toEqual(['cut_name', 'cut_name']);
  expect(cut.className).toContain('truncate');
});
