import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { AllLink } from './all-link';

afterEach(cleanup);

test('a card that lists only some of its rows says how many of how many beside the link', async () => {
  const { container } = await render(<AllLink href="/traces/" noun="traces" listed={8} total={75} />);

  expect(container.textContent).toBe('8 of 75All traces');
  expect(container.querySelector('a')?.textContent).toBe('All traces');
});

test('a card that lists every row, or does not know yet how many there are, is the link alone', async () => {
  const whole = await render(<AllLink href="/traces/" noun="traces" listed={3} total={3} />);
  expect(whole.container.textContent).toBe('All traces');

  const loading = await render(<AllLink href="/traces/" noun="traces" listed={0} total={undefined} />);
  expect(loading.container.textContent).toBe('All traces');
});
