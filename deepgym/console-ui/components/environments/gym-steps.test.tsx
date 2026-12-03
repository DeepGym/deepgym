import { afterEach, expect, test } from 'bun:test';
import { cleanup, render } from '@/test/dom';
import { GymSteps } from './gym-steps';

afterEach(cleanup);

test('four steps take a gym folder to one listed in DeepGym, each a title and one command to copy', async () => {
  await render(<GymSteps />);

  const steps = [...document.querySelectorAll('li')].map((step) => [
    step.querySelector('h2')?.textContent,
    step.querySelector('code')?.textContent,
  ]);
  // Check and approve are what `deepgym new` prints for a gym it writes, in Docker: both run the
  // gym's code, which an agent may have written. Approve has the flags that record an approval.
  expect(steps).toEqual([
    ['Build a gym', 'deepgym build ./repo --agent claude'],
    ['Check it', 'deepgym check GYM --mode docker'],
    ['Approve it', 'deepgym qa GYM --mutants --mode docker --approve --by "Your Name"'],
    ['List it in DeepGym', 'deepgym register GYM'],
  ]);
});

test('under the steps: what GYM can be, what a gym folder holds and what the commands need', async () => {
  await render(<GymSteps />);

  const lines = [...document.querySelectorAll('p')].map((line) => line.textContent);
  // Any gym folder of your own, and the name rule of the command that writes one.
  expect(lines[0]).toStartWith(
    'GYM is a gym folder of your own: the one deepgym build prints on its Gym: line',
  );
  expect(lines[0]).toContain('NAME is lowercase snake_case');
  // The folder as .github/CONTRIBUTING.md lists it.
  const files = [...document.querySelectorAll('dt')].map((name) => name.textContent);
  expect(files).toEqual(['task.md', 'verifier.py', 'reference_solution.py', 'metadata.json']);
  // Docker, or the mode that runs the gym on this machine, and what it can read there.
  expect(lines[1]).toStartWith(
    "Build, check and approve run the gym's code in Docker, so Docker must be running.",
  );
  expect(lines[1]).toContain('--mode local runs it on this machine instead');
  expect(lines[1]).toContain('API keys');
  expect(lines[2]).toBe(
    'Registered, a gym lists here as local/ and its folder name; deepgym register --remove local/NAME takes it out.',
  );
});
