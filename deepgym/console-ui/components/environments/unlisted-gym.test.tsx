import { afterEach, expect, test } from 'bun:test';
import { cleanup, render, settle } from '@/test/dom';
import { environment, serve } from '@/test/environment-detail';
import { navigation } from '@/test/navigation';
import { PASSING } from '@/test/qa';

// After the navigation mock, so the page reads ?id= and ?tab= from it.
const { EnvironmentDetailPage } = await import('./environment-detail-page');

afterEach(cleanup);

test('a library gym you checked but never ran shows its report, though no list has the gym', async () => {
  navigation.reset('/environments/detail/', 'id=todo_list&tab=qa');
  // The lists serve() gives have neither the gym nor its report.
  serve({
    '/api/environments/todo_list': () => Response.json(environment('todo_list')),
    '/api/qa?environment=todo_list': () => Response.json([{ ...PASSING, environment: 'todo_list' }]),
  });
  await render(<EnvironmentDetailPage />);
  await settle();

  const panel = document.querySelector('[role="tabpanel"]')?.textContent;
  expect(panel).toContain('Reference solution must pass');
  expect(panel).not.toContain('Not checked yet.');
});
