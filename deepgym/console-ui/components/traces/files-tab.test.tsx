import { afterEach, expect, mock, test } from 'bun:test';
import type { FileChange, Trace } from '@/lib/types';
import { button, cleanup, click, pageText, render } from '@/test/dom';
import { action, cua, detail, STEPS, step } from '@/test/traces';
import { FilesTab } from './files-tab';

afterEach(cleanup);

/** The buttons of the writes to the file shown: what each says, and which one is pressed. */
const writes = () =>
  [...document.querySelectorAll('fieldset[aria-label="Writes to notes/plan.md"] button')].map(
    (item) => `${item.textContent}${item.getAttribute('aria-pressed') === 'true' ? ', pressed' : ''}`,
  );

test('each write to the file shown is a button to its step, and a rejected write says so in words', async () => {
  const rejected = step(5, {
    action: action({ action_type: 'write_file', path: 'notes/plan.md', content: 'step three' }),
    applied: false,
  });
  const onSelect = mock();
  await render(
    <FilesTab trace={detail('t', {}, [...STEPS, rejected]).trace} selected={2} onSelect={onSelect} />,
  );

  // The file as of step 3, the selected one: its write is the pressed button.
  expect(writes()).toEqual(['step 2', 'step 3, pressed', 'step 5, rejected']);
  await click(button('step 5, rejected'));
  expect(onSelect).toHaveBeenLastCalledWith(4);
});

test('before a file is first written no write is pressed, and the tab says when it was', async () => {
  await render(<FilesTab trace={detail('t').trace} selected={0} onSelect={mock()} />);

  expect(writes()).toEqual(['step 2', 'step 3']);
  expect(pageText()).toContain('Not written yet at step 1; first written at step 2.');
});

/** A desktop trace that left `files_changed` on disk, or could not list them (`files_unlisted`). */
function desktop(fields: Pick<Trace, 'files_changed' | 'files_unlisted'>): Trace {
  return { ...cua().trace, ...fields };
}

const change = (
  path: string,
  kind: FileChange['change'],
  size_bytes: number | null = 18_842,
): FileChange => ({
  path,
  change: kind,
  size_bytes,
});

/** The rows of the files a desktop episode left changed, as they read, folded ones last. */
const changed = () =>
  [...document.querySelectorAll('ul[aria-label^="Files changed on disk"] li')].map(
    (item) => item.textContent,
  );

test('a desktop run lists every file it left changed on disk, with the change and the size, files in dot folders folded', async () => {
  const files = [
    change('/root/.config/libreoffice/4/user/registrymodifications.xcu', 'changed', 40_960),
    change('/root/Desktop/RampUpAndDown.xlsx', 'changed'),
    change('/root/Desktop/old.csv', 'deleted', null),
    change('/root/Desktop/report.pdf', 'created', 512),
    // A plain dotfile is no folder of settings: it stays in the list.
    change('/tmp/deepgym/.env', 'created', 64),
  ];
  await render(
    <FilesTab
      trace={desktop({ files_changed: files, files_unlisted: null })}
      selected={0}
      onSelect={mock()}
    />,
  );

  // The files a reader looks for come first; a deleted file has no size, and none is made up.
  expect(changed()).toEqual([
    '/root/Desktop/RampUpAndDown.xlsxchanged18.8 kB',
    '/root/Desktop/old.csvdeleted',
    '/root/Desktop/report.pdfcreated512 B',
    '/tmp/deepgym/.envcreated64 B',
    '/root/.config/libreoffice/4/user/registrymodifications.xcuchanged41.0 kB',
  ]);
  // A file inside a dot folder (settings, caches) is listed whole, behind one fold.
  const hidden = document.querySelector('details');
  expect(hidden?.open).toBe(false);
  expect(hidden?.querySelector('summary')?.textContent).toBe(
    '1 file in hidden folders, such as settings and caches',
  );
  expect(hidden?.textContent).toContain('registrymodifications.xcu');
  expect(pageText()).not.toContain('No files written');
  // A long path may break after a slash, and only there: each part, up to its slash, is one
  // unbroken box (it breaks inside only when it alone is wider than the line), so a name such as
  // Q4-budget.ods never splits at its hyphen.
  const path = document.querySelector('ul[aria-label="Files changed on disk"] li span');
  expect(path?.querySelectorAll('wbr')).toHaveLength(3);
  expect(path?.className).not.toContain('break-all');
  const parts = [...(path?.querySelectorAll(':scope > span') ?? [])];
  expect(parts.map((part) => part.textContent)).toEqual(['/', 'root/', 'Desktop/', 'RampUpAndDown.xlsx']);
  expect(
    parts.every((part) => part.classList.contains('inline-block') && part.classList.contains('max-w-full')),
  ).toBe(true);
});

test('with a disk listing, that is the list: what the file tool wrote follows it, under a name that says so', async () => {
  const wrote = step(1, {
    action: action({ action_type: 'write_file', path: 'Desktop/notes.txt', content: 'hi' }),
  });
  const trace = {
    ...cua({}, [wrote]).trace,
    files_changed: [change('/root/Desktop/notes.txt', 'created', 2)],
  };
  await render(<FilesTab trace={trace} selected={0} onSelect={mock()} />);

  const headings = [...document.querySelectorAll('h2')].map((heading) => heading.textContent);
  expect(headings).toEqual(['Changed on disk', 'Written with the file tool']);
  expect(changed()).toEqual(['/root/Desktop/notes.txtcreated2 B']);
  expect(document.querySelector('[aria-label="Written files"]')?.textContent).toContain('notes.txt');
});

test('a desktop run whose files could not be listed says why, plainly, and claims no file', async () => {
  await render(
    <FilesTab
      trace={desktop({ files_changed: null, files_unlisted: 'find exited 1: permission denied' })}
      selected={0}
      onSelect={mock()}
    />,
  );

  const notice = document.querySelector('[role="status"]');
  expect(notice?.textContent).toBe(
    'The files the episode changed on disk could not be listed: find exited 1: permission denied',
  );
  // Neutral: no status mark, as a note and not a warning.
  expect(notice?.querySelector('svg')).toBeNull();
  expect(changed()).toEqual([]);
  expect(pageText()).not.toContain('No files written');
});

test('a reason that is a traceback shows its first line, the rest folded with its line breaks', async () => {
  const reason =
    'SandboxError: listing failed\nTraceback (most recent call last):\n  File "session.py", line 9';
  await render(
    <FilesTab
      trace={desktop({ files_changed: null, files_unlisted: reason })}
      selected={0}
      onSelect={mock()}
    />,
  );

  const notice = document.querySelector('[role="status"]');
  expect(notice?.firstElementChild?.firstChild?.textContent).toBe(
    'The files the episode changed on disk could not be listed: SandboxError: listing failed',
  );
  const rest = notice?.querySelector('details');
  expect(rest?.open).toBe(false);
  expect(rest?.querySelector('summary')?.textContent).toBe('2 more lines');
  expect(rest?.querySelector('pre, p')?.textContent).toBe(
    'Traceback (most recent call last):\n  File "session.py", line 9',
  );
  expect(rest?.querySelector('pre, p')?.className).toContain('whitespace-pre-wrap');
  // What a program printed is in mono, so its columns line up.
  expect(rest?.querySelector('pre, p')?.className).toContain('font-mono');
});
