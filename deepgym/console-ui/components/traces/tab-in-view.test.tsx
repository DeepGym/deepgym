import { afterEach, beforeEach, expect, spyOn, test } from 'bun:test';
import { type ReactNode, use, useState } from 'react';
import { buttonStartingWith, cleanup, click, press, settle, wideWindow } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { open, openTab, panel, replaced, tab } from '@/test/trace-inspector';
import { detail } from '@/test/traces';

/** The text of each part the page scrolled to: a failed check that holds an element prints its whole page. */
let scrolledTo: (string | null)[];

beforeEach(() => {
  scrolledTo = [];
  spyOn(Element.prototype, 'scrollIntoView').mockImplementation(function (this: Element) {
    scrolledTo.push(this.textContent);
  });
});
afterEach(cleanup);

test('under the steps, a click on a tab scrolls to its content, on the open tab too', async () => {
  await open(detail('graded'));
  await click(tab('Grade'));
  expect(replaced()).toBe('id=graded&tab=grade');
  expect(scrolledTo).toEqual([panel()]);

  // The open tab asks for no other address, and the reader may have gone back up to the steps.
  navigation.router.replace.mockClear();
  await click(tab(openTab()));
  expect(replaced()).toBeUndefined();
  expect(scrolledTo).toHaveLength(2);
});

test('so does "Open grade" under the last step', async () => {
  await open(detail('graded'));
  await click(buttonStartingWith('Verdict'));
  expect(replaced()).toBe('id=graded&tab=grade');
  expect(scrolledTo).toHaveLength(1);
});

test('the content stops under the top bar, however tall that is', async () => {
  await open(detail('graded'));
  Object.defineProperty(document.querySelector('header'), 'offsetHeight', { value: 131 });
  await click(tab('Grade'));
  const content = document.querySelector<HTMLElement>('[style*="scroll-margin-top"]');
  expect(content?.style.scrollMarginTop).toBe('139px');
  // Inside a box that clips, such as a card, the browser would leave the margin out.
  expect(content?.closest('.overflow-hidden')).toBeNull();
});

test('while the server has not answered, the page stays where it is: it scrolls as the tab opens', async () => {
  const answer = Promise.withResolvers<void>();
  let ask = () => {};
  /** As in Next.js: the page stays as it was until the answer to a new address is there. */
  function Router({ children }: { children: ReactNode }) {
    const [asked, setAsked] = useState(false);
    ask = () => setAsked(true);
    if (asked) use(answer.promise);
    return children;
  }
  await open(detail('graded'), '', (page) => <Router>{page}</Router>);
  navigation.router.replace.mockImplementationOnce(() => ask());
  // A mouse opens a tab as it goes down, and its click comes later. Here an arrow opens the tab.
  await press('ArrowRight', tab('Step'));
  expect(replaced()).toBe('id=graded&tab=files');
  await click(tab('Step'));
  expect(scrolledTo).toEqual([]);

  answer.resolve();
  await settle();
  expect(scrolledTo).toHaveLength(1);
});

test('a link to a tab opens the page at its top, and the arrows change the tab in place', async () => {
  await open(detail('graded'), '&tab=grade');
  expect(openTab()).toBe('Grade');
  await press('ArrowRight', tab('Grade'));
  expect(replaced()).toBe('id=graded&tab=logs');
  expect(scrolledTo).toEqual([]);
});

test('beside the steps the content is in view already, so nothing scrolls', async () => {
  wideWindow();
  await open(detail('graded'));
  await click(tab('Grade'));
  await click(buttonStartingWith('Verdict'));
  expect(replaced()).toBe('id=graded&tab=grade');
  expect(scrolledTo).toEqual([]);
});
