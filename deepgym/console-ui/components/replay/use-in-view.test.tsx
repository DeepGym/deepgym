import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { fakeInView, realInView, scrollInView } from '@/test/in-view';
import { useInView } from './use-in-view';

afterEach(() => {
  cleanup();
  realInView();
});

function Box({ name, once }: { name: string; once?: boolean }) {
  const [ref, inView] = useInView<HTMLParagraphElement>({ once });
  return <p ref={ref}>{`${name} ${inView ? 'in view' : 'out of view'}`}</p>;
}

const said = () => [...document.querySelectorAll('p')].map((box) => box.textContent);

test('a box is in view while any of it shows; with once it stays so from the first time it showed', async () => {
  fakeInView();
  await render(
    <>
      <Box name="plain" />
      <Box name="once" once />
    </>,
  );
  expect(said()).toEqual(['plain in view', 'once in view']);

  await scrollInView(() => false);
  expect(said()).toEqual(['plain out of view', 'once in view']);
});
