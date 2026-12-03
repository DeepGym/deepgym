import { afterEach, beforeEach, expect, test } from 'bun:test';
import { breadcrumb, cleanup, render } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock: the header reads the path.
const { AddEnvironmentPage } = await import('./add-environment-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/environments/add/'));

test('a page under Environments, ending in the command that lists a gym here', async () => {
  await render(<AddEnvironmentPage />);

  expect(breadcrumb()?.textContent).toBe('Environments/Add environment');
  expect(breadcrumb()?.querySelector('a')?.getAttribute('href')).toMatch(/^\/environments\/?$/);
  expect(document.querySelector('h1')?.textContent).toBe('Add environment');
  expect([...document.querySelectorAll('li code')].at(-1)?.textContent).toBe('deepgym register GYM');
});
