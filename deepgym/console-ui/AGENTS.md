# console-ui: interface rules

The DeepGym console: Next.js 16 static export, React 19, Tailwind 4, bun, Biome, the
vendored BoardUI kit in `components/base` and affectUI pieces in `components/affect`.
Every page follows these rules. `test/ui-rules.test.ts` enforces the mechanical ones and
fails `bun test` when a page breaks them.

## 1. One frame

- The shell is fixed: the sidebar sits on the window background (`bg-background-shell`), and
  every page renders inside the inset panel (`bg-background-full`). Pages never draw their
  own frame, floating sidebar or second canvas.
- A page is: `PageHeader` (breadcrumb when it is a detail page, title, one line of
  description, actions on the right), then its content. Nothing above the header.
- Detail pages use the `Breadcrumb` from `components/base/breadcrumb`, never a hand-made
  "Runs / id" eyebrow.

## 2. Surfaces, radius, borders

| Role | Class |
| --- | --- |
| Page panel | `bg-background-full` |
| Card | `Card` from `components/ui/card` (`bg-background-primary-default`, hairline, `rounded-2xl`) |
| Inset inside a card (code, quote, notice) | `bg-background-secondary-default`, `rounded-xl` |
| Selected or hovered row | `bg-background-secondary-hover` |
| Hairline | `border-separator-border` |

- One card level. A card never contains another card; group inside a card with spacing
  or a hairline divider.
- Radius scale: `rounded-2xl` cards and panels, `rounded-xl` insets and inputs,
  `rounded-lg` buttons, nav rows and tabs, `rounded-full` chips and dots. No `rounded-3xl`
  or arbitrary radii.
- Borders are 1px hairlines in neutral tokens. No colored card borders (a green border to
  say "passed" is a status, and status has its own component). `ring-2` only for focus.

## 3. Type

- Sizes only from the tokens: `text-title-1-*` page title, `text-body-medium` card title
  (primary), `text-body-*` controls and chrome, `text-body-2-*` rows and body text, `text-caption-1-*`
  meta and labels. Always with a weight. No `text-[Npx]`.
- Section and field labels are sentence case: `text-section-label` (12px medium, tertiary).
  No uppercase, no letter-spacing, no tracked mono overlines.
- Mono (`font-mono`) only for identifiers, commands, paths, code and numbers in tables.
  Numbers use `tabular-nums`.
- Three text tones: primary, secondary, tertiary. No fourth gray, no gradient text.

## 4. Status has one vocabulary

- Lifecycle: `StatusBadge` (queued, running, completed, failed, cancelled).
- Verdict: `VerdictBadge`: pass, fail, or "no verdict" plus the error type. A missing
  verdict is never shown as 0 or as fail.
- Score: `ScoreChip` or the score bar, never a third style.
- Show a state once per view. When the header says "no verdict", the transcript and tabs
  do not repeat the same notice; they show what is specific to them.
- Never color alone: every colored state has a word or icon next to it.

## 5. Selection and accent

- Accent blue marks the one primary action on a page and keyboard focus. Selected rows,
  steps and nav items use the hover surface with primary text, not an accent fill or a
  colored ring.
- Icons in chrome and rows are one gray (`text-foreground-icon-secondary`); 16px in rows,
  20px in card headers.

## 6. Layout

- No clipping from 1024px up: grids collapse to one column before they overflow, wide
  tables scroll horizontally inside their card, long values wrap or truncate with a
  `title` or tooltip that shows the full value.
- Metric strips wrap to a second row instead of truncating labels.
- Spacing on the 4px grid: 24px between page sections, 16px card padding, 12px between
  rows, 8px inside a control.

## 7. States

- Loading: the shared `Loading` from `components/ui/loading`, in the place the content will
  appear.
- Empty: say what will appear here and offer the one valid next step.
- Error: say what failed and how to recover; keep the data already shown.

## 8. Copy

- Sentence case everywhere, plain words, no em dashes, no invented numbers.
- Real data or an empty state; demo data says it is a demo.

## Before calling UI done

1. `bun run lint`, `bun run typecheck`, `bun test` (rules included) and `bun run build` pass.
2. Screenshot every page you touched at 1440, 1100 and 390px wide, dark and light, and
   compare it beside a page with the same role (a list beside a list, a detail beside a
   detail). Fix any difference in spacing, type, radius or status style.
3. No horizontal page scroll and nothing clipped at any of those widths.
