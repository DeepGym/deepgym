import { afterEach, expect, mock, test } from 'bun:test';
import { buttonStartingWith, cleanup, click, fakeFetch, render, settle } from '@/test/dom';
import { fakeInView, realInView, scrollInView, stepOf } from '@/test/in-view';
import { fakeObjectUrls, png } from '@/test/screenshots';
import { Harness, item, row, rows, text } from '@/test/step-list';
import { cua, detail, reply, step, UNJUDGED } from '@/test/traces';

afterEach(() => {
  cleanup();
  realInView();
});

const verdictRow = () => buttonStartingWith('Verdict');
const scrollers = (container: Element) =>
  container.querySelectorAll('[class*="overflow-y-"], [class*="overflow-auto"]');
/** The screenshots the list has on the page, as the step each is in. */
const pictures = () => [...document.querySelectorAll('section[aria-label="Steps"] img')].map(stepOf);

test("a step is one row: its number, what it did in plain words, then the model's message", async () => {
  await render(<Harness trace={detail('t')} />);

  // Every step has a row of its own, in order: no step is folded away under another.
  expect(rows().map((shown) => shown.dataset.step)).toEqual(['1', '2', '3', '4']);
  expect(document.querySelector('details')).toBeNull();
  expect(row(1)?.textContent).toBe(
    '1Run mkdir -p notes && echo hello > notes/out.txtreward 0.50Making the file.',
  );
  // One reply led to steps 1 and 2: each says it, so the reason is on the row a reader is looking at.
  expect(row(2)?.textContent).toBe('2Write notes/plan.mdMaking the file.');
  expect(row(3)?.textContent).toBe('3Write notes/plan.mdRevising the plan.');
  expect(row(4)?.textContent).toBe('4Finishdone');
  // A screen reader hears the message as what the step is described by.
  const described = row(3)?.getAttribute('aria-describedby') ?? 'none';
  expect(document.getElementById(described)?.textContent).toBe('Revising the plan.');
  expect(row(3)?.getAttribute('aria-label')).toBe('Step 3, Write notes/plan.md, File');
});

test('the selected step opens: the rest of its message on expand, what came back, and why it failed', async () => {
  const output = (content: string) => ({ content, step: 0, done: false, screenshot: null, metadata: null });
  const steps = [
    step(1, {
      messages: reply('Listing the folder.\nThen I will read the notes.\nAnd then write.'),
      observation: output('notes\nREADME.md'),
    }),
    step(2, {
      messages: reply('Reading them.'),
      exit_code: 1,
      observation: output('cat: nope: No such file'),
    }),
    step(3, { messages: reply('Giving up.'), error: 'sandbox died', observation: null, exit_code: null }),
  ];
  await render(<Harness trace={detail('t', {}, steps)} />);
  /** The message on the row of step `index`. */
  const message = (index: number) =>
    document.getElementById(row(index)?.getAttribute('aria-describedby') ?? 'none');
  const rest = () => document.querySelector(`section[aria-label="Steps"] details`);

  // Step 1 is selected: its row has the first line of its message, wrapped and never cut, and the
  // rest is one click away, folded until then. Its output is under it.
  expect(message(1)?.textContent).toBe('Listing the folder.');
  expect(message(1)?.className).toContain('break-words');
  expect(rest()?.hasAttribute('open')).toBe(false);
  expect(rest()?.querySelector('summary')?.textContent).toBe('2 more lines');
  expect(rest()?.textContent).toEndWith('Then I will read the notes.\nAnd then write.');
  // The model's words keep the sans face; only what a program printed is in mono.
  expect(rest()?.querySelector('p')?.className).not.toContain('font-mono');
  expect(item(1)).toEndWith('notes\nREADME.md');
  // The other rows keep to one line of the message, and show nothing of what came back.
  expect(message(2)?.className).toContain('truncate');
  expect(item(2)).toBe('2Run lsExit code 1Reading them.');

  // A message of one line has nothing more to open.
  await click(row(2));
  expect(rest()).toBeNull();
  // A command that exited non-zero says its code and the line that reads as an error, then all that came back.
  expect(item(2)).toEndWith('Reading them.Exit code 1\ncat: nope: No such filecat: nope: No such file');
  expect(message(1)?.className).toContain('truncate');
  expect(item(1)).not.toContain('README.md');

  // A step that failed before anything came back says why, and no output is made up for it.
  await click(row(3));
  expect(item(3)).toEndWith('Giving up.sandbox died');
});

test('a desktop step shows the screen it left, asked for only while its row is in view', async () => {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return png();
  });
  const revoked = fakeObjectUrls();
  fakeInView((target) => stepOf(target) <= 2);
  await render(<Harness trace={cua()} />);
  await settle();

  // The picture is in the row, under its words, so a click on it selects the step.
  expect(pictures()).toEqual([1, 2]);
  expect(row(1)?.textContent).toBe('1Click at (407, 179)Reply 1.');
  // Frame f is the screen step f left: the row of step 1 shows the screen after it, not the start.
  expect(requested).toEqual(['/api/traces/cua/steps/1/screenshot', '/api/traces/cua/steps/2/screenshot']);
  expect(revoked).toEqual([]);

  // The list scrolls on: the rows that left let go of their screens, so a long trace holds few.
  await scrollInView((target) => [5, 6].includes(stepOf(target)));
  expect(pictures()).toEqual([5, 6]);
  expect(requested.slice(2)).toEqual([
    '/api/traces/cua/steps/5/screenshot',
    '/api/traces/cua/steps/6/screenshot',
  ]);
  expect(revoked).toEqual(['blob:shot-1', 'blob:shot-2']);
});

test('a step that left no screen has words alone, and a trace without screens has no picture at all', async () => {
  fakeFetch(() => png());
  fakeObjectUrls();
  fakeInView();
  const steps = cua().trace.steps.with(1, step(2, { error: 'sandbox died', observation: null }));
  const { rerender } = await render(<Harness trace={cua({}, steps)} />);
  await settle();

  expect(pictures()).toEqual([1, 3, 4, 5, 6]);
  expect(text()).not.toContain('no screenshot');

  await rerender(<Harness trace={detail('t')} />);
  await settle();
  expect(pictures()).toEqual([]);
});

test('a trace without a verdict shows the badge and no score: never a 0, never a fail', async () => {
  await render(<Harness trace={detail('crashed', UNJUDGED)} />);

  // The badge alone (no verdict, with the error type): no number stands in for a score.
  expect(verdictRow()?.textContent).toBe('Verdictno verdictprovider_errorOpen grade');
  expect(text()).not.toContain('0.00');
  expect(text()).not.toMatch(/\bfail\b/);
  // The page header gives the reason, once: the list does not say it again.
  expect(text()).not.toContain('No verdict (provider_error)');
  expect(text()).not.toContain('was not judged, so there is no score');
});

test('a step reward shows as its score, and a step without one shows nothing, never 0.00', async () => {
  const { rerender } = await render(<Harness trace={detail('t')} />);
  expect(row(1)?.textContent).toContain('reward 0.50');
  expect(row(1)?.getAttribute('aria-label')).toContain('step reward 0.50');
  // A step verifier ran but did not judge step 2: the row says nothing, the Step tab says why.
  expect(row(2)?.textContent).not.toMatch(/reward|verdict|0\.00/);

  const plain = detail('plain', {}, [step(1), step(2)]);
  plain.trace.provenance.env.step_verifier_sha256 = null;
  await rerender(<Harness trace={plain} />);
  expect(text()).not.toMatch(/reward|0\.00/);
});

test('a hundred steps all render, inside the one element that scrolls', async () => {
  const steps = Array.from({ length: 100 }, (_, index) => step(index + 1));
  const { container } = await render(<Harness trace={detail('long', {}, steps)} />);

  expect(scrollers(container)).toHaveLength(1);
  const [list] = scrollers(container);
  expect(list.querySelectorAll('[data-step]')).toHaveLength(100);
  // One counter, in the words every other place uses for it.
  expect(text()).toContain('Step 1 of 100');
  // The controls above the list and the verdict under it stay put.
  expect(list.contains(document.querySelector('button[aria-label="Play"]'))).toBe(false);
  expect(list.contains(verdictRow() ?? null)).toBe(false);
});

test('a step row holds one icon at most, the mark of a failed step, and the jump to it is words', async () => {
  const steps = Array.from({ length: 100 }, (_, index) =>
    step(index + 1, index === 41 ? { error: 'sandbox died' } : index === 60 ? { exit_code: 1 } : {}),
  );
  await render(<Harness trace={detail('long', {}, steps)} />);

  const icons = rows().map((shown) => shown.querySelectorAll('svg').length);
  expect(icons).toHaveLength(100);
  expect(icons.filter((count) => count > 0)).toEqual([1]);
  expect(icons[41]).toBe(1);
  expect(document.querySelectorAll('button[aria-label="Next failed step, 1 failed"]')).toHaveLength(1);
  expect(document.querySelectorAll('button[aria-label^="Next failed step"] svg')).toHaveLength(0);
  // Every icon of the list: previous, play, next and the failed step's mark.
  expect(document.querySelectorAll('svg')).toHaveLength(4);
});

test('a lone step has no other to go to: it gets play, and no previous or next', async () => {
  const shown = () =>
    ['Previous step', 'Play', 'Next step'].filter((label) =>
      document.querySelector(`button[aria-label="${label}"]`),
    );
  const { rerender } = await render(<Harness trace={detail('one', {}, [step(1)])} />);
  expect(text()).toContain('Step 1 of 1');
  expect(shown()).toEqual(['Play']);

  await rerender(<Harness trace={detail('two', {}, [step(1), step(2)])} />);
  expect(shown()).toEqual(['Previous step', 'Play', 'Next step']);
});

test('the verdict row shows the verdict and its score, and opens the grade', async () => {
  const onShowGrade = mock();
  await render(<Harness trace={detail('t')} onShowGrade={onShowGrade} />);

  expect(verdictRow()?.textContent).toBe('Verdictpass1.00Open grade');
  await click(verdictRow());
  expect(onShowGrade).toHaveBeenCalledTimes(1);
});

test('the list draws no time: no bars, no key to them, and no time given to a model or to thinking', async () => {
  const { container } = await render(<Harness trace={cua()} />);

  expect(container.querySelectorAll('[data-bar], [data-mark]')).toHaveLength(0);
  expect(text()).not.toMatch(/measured|thinking|\d(ms|s)\b/i);
  const labels = [...container.querySelectorAll('[aria-label], [title]')].flatMap((labelled) => [
    labelled.getAttribute('aria-label'),
    labelled.getAttribute('title'),
  ]);
  expect(labels.join('\n')).not.toMatch(/measured|agent|model|thinking/i);
});

test('no steps is one line that names the next action, with the verdict still under it', async () => {
  const { container, rerender } = await render(<Harness trace={detail('empty', {}, [])} />);

  expect(text()).toContain('No steps recorded');
  expect(text()).toContain('Open the Logs tab to see why the episode ended.');
  expect(scrollers(container)).toHaveLength(0);
  expect(document.querySelector('button[aria-label="Play"]')).toBeNull();
  expect(container.querySelector('svg')).toBeNull();
  expect(verdictRow()?.textContent).toContain('pass');

  // No end event: the episode may still act, so nothing says it ended.
  await rerender(
    <Harness
      trace={detail('live', { ...UNJUDGED, status: 'incomplete', error_type: null, finished_at: null }, [])}
    />,
  );
  expect(text()).toContain('No steps recorded yet');
  expect(text()).toContain('They appear here as the episode acts.');
  expect(text()).not.toContain('ended');
  // No result yet: it reads running, never no verdict.
  expect(verdictRow()?.textContent).toBe('VerdictrunningOpen grade');
});
