/**
 * The account DeepGym runs as, which no page shows: its home folder and its login name. Text from
 * a record often holds them (an agent's `pwd`, the owner column of `ls -la`, a traceback), on
 * every kind of page. The server names both in meta tags on each page it serves, and one filter
 * (`keepAccountOffPage`) takes them out of what the page shows. Only the screen changes: the
 * records stay as they are, so a copy button copies the recorded text and a request sends it. A
 * page served another way (`bun run dev`) names neither and shows text as it is.
 */
interface Account {
  home: string | null;
  user: string | null;
}

/** What stands where the login name was. */
const HIDDEN_USER = '<user>';

/** The account this page names in its meta tags. */
export function pageAccount(): Account {
  const meta = (name: string) =>
    document.querySelector<HTMLMetaElement>(`meta[name="${name}"]`)?.content || null;
  return { home: meta('deepgym-home'), user: meta('deepgym-user') };
}

/** `text` with the characters a regular expression gives a meaning to escaped. */
const literal = (text: string): string => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// A letter, a digit or an underscore in any script: what a word is made of.
const WORD = String.raw`\p{L}\p{N}_`;

/**
 * What hides `account` in a text: the home folder as `~` where a path starts with it, and the
 * login name as `<user>` where it stands as its own word; null when the account names neither.
 * A path only starts with the home folder when the folder's whole name ends there (`/home/ann/x`,
 * never `/home/anna`), and a longer word that holds the login name (`annual`) stays as it is. The
 * login is hidden in any letter case (`Ann`): it is most often its owner's name, which prose
 * capitalizes. Text it has hidden comes back unchanged, so hiding twice is hiding once.
 */
export function accountHider({ home, user }: Account): ((text: string) => string) | null {
  if (!home && !user) return null;
  // Not inside a longer path: after a letter, `.` or `~`, unless the letter is an option's
  // (`-I/home/ann`); a slash before it only doubles one, as in `file:///home/ann`. Nor after a
  // login hidden here, which was a word's last letter. And the name not going on past it: a dot
  // ends it only before a space or the end, as a full stop does.
  const option = String.raw`(?<=(?<![${WORD}-])-\p{L})`;
  const after = String.raw`(?:(?<![${WORD}.\\~-])|${option})(?<!${literal(HIDDEN_USER)})`;
  const path = home && new RegExp(String.raw`${after}${literal(home)}(?![${WORD}-]|\.\S)`, 'gu');
  const word = user && new RegExp(`(?<![${WORD}])${literal(user)}(?![${WORD}])`, 'giu');
  return (text) => {
    const shown = path ? text.replace(path, '~') : text;
    // Split at what was hidden already, so a login that the placeholder spells is not hidden again.
    return word
      ? shown
          .split(HIDDEN_USER)
          .map((part) => part.replace(word, HIDDEN_USER))
          .join(HIDDEN_USER)
      : shown;
  };
}

/**
 * `text` with the account this page names hidden, for code that cuts a text short or splits it into
 * pieces before it is shown: the page filter reads one piece at a time, so it can't hide a home
 * folder or a login name split in two (`/Users/an...`).
 */
export function hiddenOnPage(text: string): string {
  return accountHider(pageAccount())?.(text) ?? text;
}

/** The attributes whose text a page shows: a tooltip, what a screen reader says, an image's text. */
const SHOWN_ATTRIBUTES = ['title', 'alt', 'placeholder', 'aria-label', 'aria-description', 'aria-valuetext'];

/**
 * The mark of an element whose text its component hid itself (`hiddenOnPage`) before splitting it
 * into pieces, each a text of its own: the filter leaves that text alone, since a piece read alone
 * can make a word of part of one (`team_` then `ann/`). Its attributes are still hidden.
 */
const MARK = 'data-account-hidden';
export const HIDDEN_ALREADY = { [MARK]: '' } as const;

/**
 * Text kept as it is: what a person edits (a form sends what it holds, so it keeps the recorded
 * text), code, and text hidden already (`HIDDEN_ALREADY`).
 */
const KEPT = `textarea, [contenteditable], script, style, [${MARK}]`;

/** Hide the account in `node` and everything under it (`hide`). */
function hideUnder(node: Node, hide: (text: string) => string) {
  const walker = document.createTreeWalker(node, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  for (let at: Node | null = node; at; at = walker.nextNode()) {
    if (at instanceof Text) {
      if (at.parentElement?.closest(KEPT)) continue;
      const shown = hide(at.data);
      if (shown !== at.data) at.data = shown;
    } else if (at instanceof Element) {
      for (const name of SHOWN_ATTRIBUTES) hideAttribute(at, name, hide);
    }
  }
}

function hideAttribute(element: Element, name: string, hide: (text: string) => string) {
  const value = element.getAttribute(name);
  if (value === null) return;
  const shown = hide(value);
  if (shown !== value) element.setAttribute(name, shown);
}

/**
 * Hide the account in what `root` shows (`accountHider`), now and as the page changes, until the
 * returned function is called. It changes only the text of the page, never what a component holds:
 * React keeps the recorded values, and writes them again only when they change, to be hidden again.
 */
export function keepAccountOffPage(root: Node, hide: (text: string) => string): () => void {
  hideUnder(root, hide);
  const observer = new MutationObserver((records) => {
    for (const record of records) {
      if (record.type === 'attributes' && record.attributeName && record.target instanceof Element) {
        hideAttribute(record.target, record.attributeName, hide);
      } else if (record.type === 'characterData') {
        hideUnder(record.target, hide);
      } else {
        for (const added of record.addedNodes) hideUnder(added, hide);
      }
    }
  });
  observer.observe(root, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: SHOWN_ATTRIBUTES,
  });
  return () => observer.disconnect();
}
