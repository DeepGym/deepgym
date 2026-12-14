import { afterEach, describe, expect, test } from 'bun:test';
import { cleanup, nameAccount } from '@/test/dom';
import { accountHider, hiddenOnPage, keepAccountOffPage, pageAccount } from './account';

const ANN = { home: '/Users/ann', user: 'ann' };
const hide = (text: string, account: Parameters<typeof accountHider>[0] = ANN) =>
  accountHider(account)?.(text);

describe('the home folder shows as ~ where a path starts with it', () => {
  test.each([
    ['/Users/ann/work/gym', '~/work/gym'],
    ['/Users/ann', '~'],
    ['cd /Users/ann.', 'cd ~.'],
    ['"cwd": "/Users/ann/w"', '"cwd": "~/w"'],
    ['PATH=/usr/bin:/Users/ann/.local/bin', 'PATH=/usr/bin:~/.local/bin'],
    ["ls -la '/Users/ann/x y'", "ls -la '~/x y'"],
    ['file:///Users/ann/x', 'file://~/x'],
  ])('%s', (text, shown) => {
    expect(hide(text)).toBe(shown);
  });

  test('a Windows home folder too', () => {
    const windows = { home: String.raw`C:\Users\ann`, user: null };
    expect(hide(String.raw`C:\Users\ann\gym`, windows)).toBe(String.raw`~\gym`);
  });

  test("after an option's letter too, and not after a word's", () => {
    // A home folder not named after the login: only the home rule can hide it.
    const smith = { home: '/home/ann.smith', user: 'asmith' };
    expect(hide('cc -I/home/ann.smith/inc -L/home/ann.smith/lib', smith)).toBe('cc -I~/inc -L~/lib');
    const others = 'x-I/home/ann.smith/inc bin/home/ann.smith/x';
    expect(hide(others, smith)).toBe(others);
  });

  test('only by the whole name of the folder, as written', () => {
    const dotted = { home: '/Users/a.b', user: null };
    expect(hide('/Users/a.b/x and /Users/aXb/x', dotted)).toBe('~/x and /Users/aXb/x');
    const others = '/Users/a.bc/x /Users/a.b.old/x /srv/Users/a.b/x /users/A.B/x';
    expect(hide(others, dotted)).toBe(others);
  });
});

describe('the login name is hidden where it stands as its own word', () => {
  test.each([
    ['drwx------  6 ann  staff  192 .', 'drwx------  6 <user>  staff  192 .'],
    ['/data/Users/ann/x', '/data/Users/<user>/x'],
    ['/Users/ann.old/notes', '/Users/<user>.old/notes'],
    ['ann-notes, me@ann.example', '<user>-notes, me@<user>.example'],
    // A login is most often a name, which prose capitalizes.
    ['Ann wrote it. ANN', '<user> wrote it. <user>'],
  ])('%s', (text, shown) => {
    expect(hide(text)).toBe(shown);
  });

  test('a longer word that holds it stays as it is', () => {
    const text = 'github.com/annxyz, /Users/anna/x, annual, channel, Annabel, éann, ann_2';
    expect(hide(text)).toBe(text);
  });

  test('only by the whole name, as written', () => {
    expect(hide('a.b wrote it, aXb did not', { home: null, user: 'a.b' })).toBe(
      '<user> wrote it, aXb did not',
    );
  });
});

test('hiding twice is hiding once, even for a login the placeholder spells', () => {
  const user = { home: '/home/user', user: 'user' };
  const once = hide('/home/user/x by user', user) ?? '';
  expect(once).toBe('~/x by <user>');
  expect(hide(once, user)).toBe(once);
  // A path that goes on from the login, not one that starts with the home folder, stays so.
  const service = { home: '/srv/app', user: 'svc' };
  expect(hide('svc/srv/app/x', service)).toBe('<user>/srv/app/x');
  expect(hide('<user>/srv/app/x', service)).toBe('<user>/srv/app/x');
});

test('an account that names neither hides nothing', () => {
  expect(accountHider({ home: null, user: null })).toBeNull();
});

describe('a page', () => {
  afterEach(cleanup);

  test('names the account in its meta tags, or none, and hides the one it names', () => {
    expect(pageAccount()).toEqual({ home: null, user: null });
    expect(hiddenOnPage('/Users/ann/x by ann')).toBe('/Users/ann/x by ann');
    nameAccount('/Users/ann', 'ann');
    expect(pageAccount()).toEqual({ home: '/Users/ann', user: 'ann' });
    expect(hiddenOnPage('/Users/ann/x by ann')).toBe('~/x by <user>');
  });

  // Each attribute a browser shows a person: as a tooltip, in place of an image, or read aloud.
  test.each(['title', 'alt', 'placeholder', 'aria-label', 'aria-description', 'aria-valuetext'])(
    'shows its %s attribute without the account',
    (name: string) => {
      const hider = accountHider(ANN);
      if (!hider) throw new Error('no hider');
      document.body.innerHTML = `<img ${name}="/Users/ann/x by ann">`;
      keepAccountOffPage(document.body, hider)();
      expect(document.querySelector('img')?.getAttribute(name)).toBe('~/x by <user>');
    },
  );

  test('shows text without the account as it changes, and keeps what a person edits', async () => {
    const hider = accountHider(ANN);
    if (!hider) throw new Error('no hider');
    document.body.innerHTML = '<p title="by ann">/Users/ann/x</p><textarea>/Users/ann/notes</textarea>';
    const stop = keepAccountOffPage(document.body, hider);
    const [shown, edited] = [document.querySelector('p'), document.querySelector('textarea')];
    expect([shown?.textContent, shown?.title, edited?.value]).toEqual([
      '~/x',
      'by <user>',
      '/Users/ann/notes',
    ]);

    // What a component writes later, as React does on a new render.
    const added = document.createElement('span');
    added.setAttribute('aria-label', 'owner ann');
    added.textContent = 'ann staff';
    document.body.append(added);
    if (shown?.firstChild instanceof Text) shown.firstChild.data = '/Users/ann/y';
    shown?.setAttribute('title', 'cwd /Users/ann');
    await Promise.resolve();
    expect([added.textContent, added.getAttribute('aria-label')]).toEqual(['<user> staff', 'owner <user>']);
    expect([shown?.textContent, shown?.title]).toEqual(['~/y', 'cwd ~']);

    stop();
    added.textContent = 'ann again';
    await Promise.resolve();
    expect(added.textContent).toBe('ann again');
  });
});
