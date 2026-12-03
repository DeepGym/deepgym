import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { FirstGym } from './first-gym';

afterEach(cleanup);

test('three steps take a repository to an approved gym, each a title and one command to copy', async () => {
  await render(<FirstGym />);

  const steps = [...document.querySelectorAll('li')].map((step) => [
    step.querySelector('h2')?.textContent,
    step.querySelector('code')?.textContent,
  ]);
  expect(steps).toEqual([
    ['Build your first gym', 'deepgym build ./repo --agent claude'],
    ['Read the verifier it wrote', 'less GYM/verifier.py'],
    ['Approve the gym', 'deepgym qa GYM --mutants --mode docker --approve --by "Your Name"'],
  ]);
  // Nothing to read through before the first command. The one line of prose comes after the steps
  // and says what the placeholder in the last two stands for.
  expect([...document.querySelectorAll('p')].map((line) => line.textContent)).toEqual([
    'GYM is the folder the build prints on its Gym: line.',
  ]);
});
