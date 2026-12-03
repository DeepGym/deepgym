import { afterEach, beforeEach, expect, test } from 'bun:test';
import { cleanup, click } from '@/test/dom';
import { fakeInView, realInView } from '@/test/in-view';
import { fakeObjectUrls } from '@/test/screenshots';
import { row, selectedStep } from '@/test/step-list';
import { open, openTab, panel, tabs, text } from '@/test/trace-inspector';
import { action, cua, screenSteps } from '@/test/traces';

afterEach(() => {
  cleanup();
  realInView();
});
beforeEach(() => {
  fakeObjectUrls();
});

test('a desktop trace opens on the Screen tab, beside a step list of screens, and a step picked in the list is the screen shown', async () => {
  // Every row and thumb in view, so each holds its screen.
  fakeInView();
  const requested = await open(cua());

  expect(tabs()).toEqual(['Screen', 'Step', 'Grade', 'Logs', 'Info']);
  expect(openTab()).toBe('Screen');
  // A thumb for each of the six steps, numbered as the list numbers them.
  expect(document.querySelectorAll('[aria-label="Filmstrip"] [data-step]')).toHaveLength(6);
  expect(requested).toContain('/api/traces/cua/steps/1/screenshot');
  // One way to move: the previous, play and next over the step list, and none by the frame.
  expect(document.querySelectorAll('button[aria-label="Next step"]')).toHaveLength(1);
  expect(document.querySelectorAll('[role="tabpanel"] button[aria-label="Next step"]')).toHaveLength(0);
  // One count of steps on the page, the list's.
  expect(text('section[aria-label="Steps"]')).toContain('Step 1 of 6');
  expect(panel()).not.toMatch(/\d \/ \d/);
  // The drag and the typed text are steps of the list, named for what they did, each with its screen.
  expect(row(4)?.textContent).toBe('4Drag from (120, 300) to (480, 340)Reply 4.');
  expect(row(2)?.textContent).toBe('2Type "Groceries"Reply 2.');
  expect(document.querySelectorAll('section[aria-label="Steps"] [data-step] img')).toHaveLength(6);

  // Picking a step in the list moves the screen to it: the screen the step left, and what it did.
  const screen = () => document.querySelector<HTMLImageElement>('[role="tabpanel"] img[alt^="Screen"]')?.alt;
  expect(screen()).toBe('Screen after step 1');
  await click(row(4));
  expect(selectedStep()).toBe('4');
  expect(screen()).toBe('Screen after step 4');
  expect(panel()).toContain('Step 4Drag from (120, 300) to (480, 340)');
  await click(row(2));
  expect(screen()).toBe('Screen after step 2');
  expect(panel()).toContain('Step 2Type "Groceries"');
});

test('a desktop run that left files on disk has a Files tab that counts the files on disk', async () => {
  const left = (path: string) => ({ path, change: 'created' as const, size_bytes: 10 });
  const trace = cua();
  trace.trace.files_changed = [left('/root/.cache/a'), left('/root/Desktop/out.xlsx')];
  await open(trace, '&tab=files');
  expect(tabs()).toEqual(['Screen', 'Step', 'Files2', 'Grade', 'Info']);
  expect(panel()).toContain('/root/Desktop/out.xlsx');

  // One that also wrote a file with its file tool: the listing holds that file too, so it is the
  // count. A write_file path is relative and the listing's absolute, so the two cannot be matched.
  cleanup();
  const steps = screenSteps('cua');
  steps[1] = {
    ...steps[1],
    action: action({ action_type: 'write_file', path: 'Desktop/out.xlsx', content: 'x' }),
  };
  const both = cua({}, steps);
  both.trace.files_changed = [left('/root/Desktop/out.xlsx'), left('/root/Desktop/notes.txt')];
  await open(both, '&tab=files');
  expect(tabs()).toEqual(['Screen', 'Step', 'Files2', 'Grade', 'Info']);

  // Files it could not list: the tab is there, to say why, with no count to claim.
  cleanup();
  const unlisted = cua();
  unlisted.trace.files_unlisted = 'sandbox gone before scoring';
  await open(unlisted, '&tab=files');
  expect(tabs()).toEqual(['Screen', 'Step', 'Files', 'Grade', 'Info']);
  expect(panel()).toContain('could not be listed: sandbox gone before scoring');

  // Compared, and nothing changed: no tab.
  cleanup();
  const none = cua();
  none.trace.files_changed = [];
  await open(none);
  expect(tabs()).toEqual(['Screen', 'Step', 'Grade', 'Logs', 'Info']);

  // An empty listing beside a write_file: the tab stays, so the file tool's tree can be read, with
  // no count, since the listing found nothing.
  cleanup();
  const wrote = cua({}, steps);
  wrote.trace.files_changed = [];
  await open(wrote, '&tab=files');
  expect(tabs()).toEqual(['Screen', 'Step', 'Files', 'Grade', 'Info']);
  expect(panel()).toContain('Written with the file tool');
});

test('a desktop trace that also wrote files keeps to five tabs: its logs go to the end of Info', async () => {
  const steps = screenSteps('cua');
  steps[1] = {
    ...steps[1],
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'step one' }),
    step_verifier: { score: 1, details: 'plan.md written' },
  };
  await open(cua({}, steps), '&tab=info');

  expect(tabs()).toEqual(['Screen', 'Step', 'Files1', 'Grade', 'Info']);
  expect(openTab()).toBe('Info');
  expect(text('[role="tabpanel"] section[aria-label="Logs"]')).toContain('plan.md written');
  // The timing at the end of Info is on the page's steps: it marks the selected one and picks another.
  const slowest = () => [
    ...document.querySelectorAll('[role="tabpanel"] section[aria-label="Slowest steps"] button'),
  ];
  const marked = () =>
    slowest().map((item) => item.getAttribute('aria-current') && item.getAttribute('data-step'));
  expect(marked()).toEqual(['1', null, null, null, null, null]);
  await click(slowest()[3]);
  expect(selectedStep()).toBe('4');
  expect(marked()).toEqual([null, null, null, '4', null, null]);

  // With a Logs tab the logs are on it, and Info does not repeat them.
  cleanup();
  await open(cua(), '&tab=info');
  expect(document.querySelectorAll('[role="tabpanel"] section[aria-label="Logs"]')).toHaveLength(0);
});
