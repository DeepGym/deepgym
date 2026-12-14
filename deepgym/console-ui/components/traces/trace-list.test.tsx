import { afterEach, beforeEach, expect, test } from 'bun:test';
import { accountHider, keepAccountOffPage, pageAccount } from '@/lib/account';
import { cleanup, fakeFetch, nameAccount, pageText, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import { cards, page, serving } from '@/test/trace-list';
import { row } from '@/test/traces';

// After the navigation mock, so the page reads its filters, order and view from it.
const { TracesPage } = await import('./traces-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/traces/'));

test('unreadable trace files are reported above the traces that could be read', async () => {
  fakeFetch(serving(() => page([row('a')], 1, { unreadable_files: 2 })));
  await render(<TracesPage />);
  await settle();

  expect(pageText()).toContain('2 trace files could not be read and are not listed');
  expect(cards()).toEqual(['a']);
});

test('every stored trace the server left out is named in one notice, a line each', async () => {
  fakeFetch(
    serving(() =>
      page([row('a')], 1, {
        unreadable_files: 1,
        unreadable: ['ep_7'],
        conflicts: [
          {
            trace_id: 'twice',
            reason: 'copies_disagree',
            episodes: ['ep_1', 'ep_2'],
            detail: "Copies of traces ['twice'] disagree; keep the right copy of each",
          },
          // Ids that differ only in case come as a conflict each, with one sentence between them.
          ...['CaseX', 'casex'].map((trace_id) => ({
            trace_id,
            reason: 'case_collision' as const,
            episodes: [],
            detail: "Trace ids ['CaseX', 'casex'] differ only in case, which exports cannot tell apart",
          })),
        ],
      }),
    ),
  );
  await render(<TracesPage />);
  await settle();

  const notices = [...document.querySelectorAll('[role="status"]')].filter((item) =>
    item.textContent?.includes('not listed'),
  );
  expect(notices).toHaveLength(1);
  expect([...notices[0].querySelectorAll('span.block')].map((line) => line.textContent)).toEqual([
    '1 trace file could not be read and is not listed; the DeepGym server log names each one.',
    '1 stored episode holds a trace that could not be read: ep_7. It is listed only if another copy of it reads.',
    "Not listed: Copies of traces ['twice'] disagree; keep the right copy of each",
    "Not listed: Trace ids ['CaseX', 'casex'] differ only in case, which exports cannot tell apart",
  ]);
  expect(cards()).toEqual(['a']);
});

test('several stored episodes that could not be read are named together', async () => {
  fakeFetch(serving(() => page([row('a')], 1, { unreadable: ['ep_7', 'ep_9'] })));
  await render(<TracesPage />);
  await settle();

  expect(pageText()).toContain(
    '2 stored episodes hold traces that could not be read: ep_7, ep_9. Each is listed only if another copy of it reads.',
  );
});

test('a store with nothing listed but something left out is not a new install', async () => {
  fakeFetch(() => page([], 0, { unreadable: ['ep_7'] }));
  await render(<TracesPage />);
  await settle();

  expect(pageText()).toContain('1 stored episode holds a trace that could not be read');
  expect(pageText()).not.toContain('No traces recorded yet');
});

// A table's name line is cut into its words, which the page filter must not read one at a time.
test.each(['grid', 'list'])(
  'the %s view hides the login in a name as the other view does',
  async (view: string) => {
    navigation.reset('/traces/', `view=${view}`);
    nameAccount('/Users/ann', 'ann');
    const hide = accountHider(pageAccount());
    if (!hide) throw new Error('no account named');
    const stop = keepAccountOffPage(document.body, hide);
    fakeFetch(serving(() => page([row('a', { environment: 'team_ann/ann-lee_gym' })])));
    await render(<TracesPage />);
    await settle();
    const shown = pageText();
    stop();

    expect(shown).toContain('team_ann/<user>-lee_gym');
    expect(shown).not.toContain('team_<user>');
  },
);
