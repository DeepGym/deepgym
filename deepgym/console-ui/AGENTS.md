# console-ui: interface rules

The DeepGym UI: Next.js 16 static export, React 19, Tailwind 4, bun, Biome.

`DESIGN.md` in this folder is the source of truth: where each part comes from, the tokens, the
type scale, density, page structure, icons and the brand mark. Read it before you add or change a
screen. `test/ui-rules.test.ts` enforces the mechanical rules and fails `bun test` when a page
breaks them.

## The short version

1. **Parts.** The vendored MIT parts in `components/affect` for everything they cover, used through
   their documented props only. Never edit or restyle a vendored file. The shared pieces in
   `components/ui` (Card, PageHeader, DataTable, EmptyState, Loading, Notice, Stat) wrap them; use
   those first. The data table is the one part that comes from `components/base`.
2. **One frame.** The sidebar sits on the window background and every page renders in the inset
   panel at full width. A page starts with `PageHeader`: breadcrumbs ending in the page name,
   actions on the right, tabs under it when the page has sub-views. No title block, no second
   frame, no drawer: every detail is a page with a URL. No announcement or changelog card, no
   stack of notices and no getting-started progress widget. The sidebar header stays as it is.
3. **Density.** 36px rows, 28px controls (24px in the top bar), 16px card padding, 8 to 16px gaps.
   An empty section is one line. No tiles of zeros. Stats are small cards, four at most on an
   overview. A card that sums up another page lists a few rows and links to the rest, no pager.
4. **Type.** Geist Sans and Geist Mono. Sizes only from the tokens, 20px at most. Mono for ids,
   commands, paths and code.
5. **Verdicts.** The UI shows only runs graded on the model's own output, and runs still going.
   Pass, partial, fail and running each have a word or a mark next to their color. A run without
   a verdict, or with an error type a provider can cause, is left out by the API, so no page has
   a "No verdict" option, column or count, even at 0. It stays on disk, and `deepgym traces scan`
   and `deepgym traces export` read it. A trace still running reads Running, never 0 or red.
6. **Icons.** Remix Icon line icons, on sidebar rows, a few actions and status marks only.
7. **Copy.** Sentence case, plain words, no em dashes, no invented numbers. The product is called
   DeepGym. Real data or a one-line empty state; demo data says it is a demo.

## Before calling UI done

1. `bun run lint`, `bun run typecheck`, `bun test` and `bun run build` pass.
2. Screenshot every page you touched at 1440, 1280, 1024 and 390px wide, dark and light, from a
   server started with an empty home folder, so only built-in gyms and demo data show.
3. No horizontal page scroll and nothing clipped at any of those widths. A table keeps its name
   and its verdict in view at 390: `NAME_CELL` on the name column, `hideBelow` on the columns that
   can go, never on a verdict.
4. `test/setup.ts` prints a page element as its tag. Keep that: without it a failing
   `expect(element).toBeNull()` runs for a minute and then passes.
