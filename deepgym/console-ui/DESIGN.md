# DeepGym UI design

The rules every screen follows. `test/ui-rules.test.ts` checks the ones a machine can check.
`AGENTS.md` is the short version for coding agents; when the two disagree, this file wins.

The product is called **DeepGym** in every string a user reads: page titles, the sidebar, empty
states and docs. The folder `console-ui` and the command `deepgym console` keep their names. The
browser tab reads the page name, then the product (`Traces · DeepGym`): a route file sets only
`title: 'Traces'` and `app/layout.tsx` adds the rest. The Overview tab reads `DeepGym`.

## 1. Where each part comes from

One source per component type. If the vendored MIT parts in `components/affect` cover it, use
theirs, in the **clean** variant. Icons come from Remix Icon. BoardUI fills the gaps those parts do
not cover, and only where a screen needs them.

- **The vendored MIT parts** in `components/affect`: one file per part, kept as its upstream ships
  it, with the upstream `LICENSE` in the folder. `components.json` points the shadcn CLI at that
  folder, so a part added with it lands there.
- **BoardUI** (MIT, https://github.com/BoardUI/boardui): vendored in `components/base`. Only the
  table is still in use.
- **Remix Icon** (`@remixicon/react`): the icon set the BoardUI kit is built on. The only icon set.

| Component type | Source file | Notes |
| --- | --- | --- |
| Button | `components/affect/button-clean.tsx` | `variant` primary, secondary, ghost, destructive; `size` sm 24, md 28, lg 32 |
| Icon button, close button | `components/affect/icon-button-clean.tsx` | `label` is required and is the tooltip |
| Badge, chip, count | `components/affect/badge-clean.tsx` | one colored badge per row |
| Card | `components/affect/card-clean.tsx` | the one card style, see section 4 |
| Breadcrumb | `components/affect/breadcrumb-clean.tsx` | lives in the top bar; last crumb is the page title |
| Tabs | `components/affect/segmented-control-clean.tsx` | `variant="underline" kind="tabs"`; each tab is a URL |
| Segmented filter, view toggle | `components/affect/segmented-control-clean.tsx` | `variant="buttons"`, with `count` per option |
| Select | `components/affect/select-clean.tsx` | |
| Checkbox | `components/affect/checkbox-clean.tsx` | |
| Text input, search field | `components/affect/text-field-clean.tsx` | has its own `label`, `hint`, `error` |
| Textarea | `components/affect/text-area-clean.tsx` | |
| Label, hint and error around a custom control | `components/affect/form-field-clean.tsx` | |
| Hover card | `components/affect/hover-card-clean.tsx` | |
| Menu | `components/affect/dropdown-menu-clean.tsx` | |
| Filter menu | `components/affect/filter-menu-clean.tsx` | |
| Tooltip | `components/affect/tooltip-clean.tsx` | text only; `shortcut` shows a key hint |
| Popover | `components/affect/popover-clean.tsx` | small facts: a hash, a reason |
| Dialog, confirm | `components/affect/dialog-clean.tsx` | for a decision, never for a detail view |
| Keyboard key | `components/affect/kbd-clean.tsx` | only in the command palette and tooltips |
| Pagination | `components/affect/pagination-clean.tsx` | |
| Skeleton | `components/affect/skeleton-clean.tsx` | same height as the row it stands for |
| Loading text | `components/affect/shimmer-loader.tsx` | at most one per screen |
| Code block | `components/affect/code-block-clean.tsx` | |
| Tree | `components/affect/tree-view-clean.tsx` | |
| Split panes | `components/affect/resizable-clean.tsx` | trace page: steps left, inspector right |
| Data table | `components/ui/data-table.tsx` on `components/base/table/table.tsx` | gap: BoardUI table with `@tanstack/react-table` |
| Charts | `recharts`, colors from the tokens | gap |
| Stat strip | `components/ui/metric-strip.tsx`, `components/ui/stat.tsx` | gap: ours, built on the card |
| App shell, sidebar, top bar | `components/shell/*` | gap: ours |
| Command palette | `components/shell/command-palette.tsx` on `cmdk` | gap: ours |
| Anything else | `react-aria-components`, styled with the tokens | ask before adding a new kind |
| Icons | `@remixicon/react`, line variants | section 6 |

A part is in the repo only while a screen imports it: the rules test fails on a part that nothing
imports. The types below have no part in the repo yet. The first screen that needs one adds the
part named here in the same change, and no other part for that type:

| Component type | Part to add | Notes |
| --- | --- | --- |
| Empty state (whole page) | `empty-state-clean` | no icon; one sentence and one action |
| Spinner | `spinner-clean` | inline only, never centered in a section |
| Separator | `separator-clean` | |
| Scroll area | `scroll-area-clean` | |
| Avatar | `avatar-clean` | author on a trace card |
| Tool call | `tool-call-card-clean` | |
| Thinking | `thinking-loader-clean` | |
| Diff summary | `change-summary-clean` | |
| Approval list | `decision-inbox-clean` | |

Shared pieces in `components/ui` wrap the parts for the cases every page has. Use them before the
part itself:

| Piece | Built on | Use |
| --- | --- | --- |
| `Card` | `card-clean` | a section of a page: `title`, `actions`, `flush` for an edge-to-edge table or list |
| `PageHeader` | `breadcrumb-clean` | the top bar: `title`, `breadcrumb`, `description`, `actions`, `tabs` |
| `DataTable`, `RowControl` | BoardUI table, `pagination-clean` | every table: sorting, paging, row actions, which columns a narrow table keeps (section 4), and `currentId` for the row that is open beside it; `RowControl` goes around a button inside a row that has an action, so pressing the button does not also open the row |
| `environmentColumn`, `nameWithDetails`, `NameLine` | `DataTable` | a name column that several tables share: the environment of a run, in mono, with the spare room and the whole name in its tooltip; the name beside a Details column of long text; and a line of a name cell that a narrow table shows whole (section 4) |
| `TextLink` | tokens | a link inside a sentence or a table cell: the accent, underlined on hover, with the focus ring |
| `AllLink` | `TextLink` | a summary card's link to the page with every row, with how many of how many the card lists |
| `MetricStrip`, `Metric`, `Stat` | `card-clean` | headline facts as a row of small cards; a `Stat` is a label, the value with its change at the end of the line, and one line under it. While a strip's data loads, `untilLoaded` gives each value a dash and no line under it; `DELTA_TONE` is the color of a change wherever one stands alone |
| `HealthTable` | `Card`, `DataTable` | how the runs of each environment, or of each provider, went: runs, pass rate and mean score of the judged runs, mean time, errors; a row opens its runs |
| `VerdictBar`, `VerdictTrack`, `VerdictSwatch` | tokens | how a set of results went: one slim bar and the count of each verdict in words next to its key; the track is the bar on its own, with a `label` that says the counts, for a table cell that writes them its own way, and `narrow` where it is a few rems wide (1px gaps and a 2px least share, so small shares leave a large one its room); the swatch is that key on its own, beside a count |
| `StatusBadge`, `VerdictBadge`, `RunVerdictBadge`, `QAStatusBadge` | `badge-clean` | a status or a verdict in its color (section 2): a lifecycle status, with `statusLabel` for its words where no badge fits; a verdict with its reason; a run's verdict once it has finished and its status before that; a QA verdict |
| `ScoreBar`, `JudgedScore` | tokens | a table's figures beside a verdict: the score as a thin bar in the verdict's color (`SCORE_FILL` is that fill for any other bar of a judged score); the score after a badge, as in "pass 1.00", and nothing before a run is judged |
| `EmptyState` | tokens | the one-line empty section: `title` and the next action |
| `Loading` | `skeleton-clean` | placeholder rows; `label` is read to screen readers |
| `Notice` | tokens | an inset verdict line, warning or error. One in a status color has its status mark; a neutral one is plain text |
| `NotLoaded` | `PageHeader`, `LoadError`, `Loading`, `EmptyState` | a detail page while it has no item to show: the API has none by that id (a 404 reads a plain "Run not found", never an error), the item could not load, it is loading, or the address names none |
| `LoadError`, `TableLoadError` | `Notice`, `EmptyState` | why a page does not show the latest of something: it never loaded, or a refresh failed and the page shows what loaded last. A table, or a card's list, that has no rows to show after a request for them failed says so in its own empty state, with `TableLoadError`: one line, announced like the notice, so only where no notice above it says the same |
| `FilterSelect`, `FilterChip`, `RangeControl` | `select-clean`, `button-clean`, `segmented-control-clean` | the filter row; `RangeControl` takes `options` when a page also offers all time, and `fullWidth` where it is a row of a phone's page |
| `CountFilter` | `segmented-control-clean`, `select-clean` | a list's filter with a few choices and a count on each: chips where they fit, and one select with the same choices and counts on a phone, where the chips would scroll out of view |
| `ChoiceChips` | `button-clean` | one choice out of a list too long, or too wordy, for one line: a button each, the pressed one is the choice, and they wrap, so none is cut. Up to six short options that fit their row stay a segmented filter |
| `Dash` | tokens | a value that is not there: not loaded, not recorded or not judged. Quiet, and never a 0 |
| `InfoTip`, `CopyButton`, `DownloadButton`, `CommandLine` | `tooltip-clean`, `icon-button-clean` | a short explanation; copy an id or a whole text; hand a text over as a file; one shell command on a quiet line with its copy button. `COPIED_MS` is how long any control says that it copied |
| `ColumnHead` | `InfoTip` | a column head that explains itself: its label with what it measures in a tip beside it. A press or Enter on the tip sorts the column, and a narrow table leaves the tip out |
| `ExplainedName`, `ErrorTypeName`, `CheckName` | `tooltip-clean`, `RowControl` | a name a record carries that explains itself: the name as it is, in mono with a dotted underline, and its words from `GET /api/glossary` (`lib/glossary`) in a tooltip that hover, keyboard focus and a tap open. No icon. Every error type and QA check name on a page is an `ErrorTypeName` or a `CheckName`, which look up the words; an error type's follow the record's verdict, or say both meanings for a count of records with and without one (`hasVerdict="counted"`). A name the glossary does not list, or one inside a link (`inLink`), is the name alone |
| `ConfirmDialog` | `dialog-clean` | ask before a destructive action |
| `FormDialog` | `dialog-clean`, `button-clean` | a dialog that holds one form: the fields, why the last send failed, and Cancel and the submit button in the footer |

Rules for the vendored parts:

- Use only the props in the part's file. Do not edit a vendored file and do not restyle a part from
  outside with classes. A look that needs changing changes in the tokens (section 2).
- One fault of a part is switched off from outside, in `app/globals.css`: a button's label and icon
  show at once. The part blurs them in on every first paint, which it does not mean to, and a first
  paint cannot be told from a changed label out there. The rule goes when the part stops.
- Do not import `components/base/*` for anything in the tables above.
- One file per type. A part comes in with its first importer and goes with its last, and a clean
  variant that comes in for a type with a plain file takes that file out in the same change.
- No drawer, no side sheet, no notification stack and no checklist with a progress bar exists in
  this list on purpose (section 5). Do not vendor one.
- Set `flush` on a `Card` only while its body is a table or a list (`flush={rows.length > 0}`). A
  flush body has no padding, so an empty or loading line would touch the card edge.
- A menu inside a `DataTable` cell has to switch the table's arrow keys off while it is open, or
  the table moves the row focus instead of the menu's. `components/sandboxes/sandbox-table.tsx`
  shows how (`setKeyboardNavigationDisabled` from `TableStateContext`).
- A part's own styles are outside the CSS layers, so a utility class cannot change a property the
  part sets: `hidden` on a `Card` does nothing. To hide or place a part, put the class on a wrapper.

## 2. Tokens

All color, radius, shadow and font values live in `app/globals.css`, in one block, with a light and
a dark value each. The vendored parts keep their own tuned colors and take only the two fonts from
us (`--aui-font`, `--aui-font-mono`), with one exception: on the dark surfaces a ghost icon button
draws its glyph in secondary text, set there through the part's own color variable
(`--ui-icbc-icon`), because a lone `...` or theme switch in the part's muted tone is too faint to
find. Our own layout reads the Tailwind classes below, whose values mirror those parts, so a
first-party surface and a vendored one sit side by side without a seam. Never write a hex value,
an arbitrary `text-[..]` or a `dark:` class in a component.

| Role | Class | Light | Dark |
| --- | --- | --- | --- |
| Page behind the panel, sidebar | `bg-background-shell` | `#f8f8f8` | `#0e0e10` |
| Content panel | `bg-background-full` | `#ffffff` | `#141416` |
| Card, field | `bg-background-primary-default` | `#ffffff` | `#1c1c1e` |
| Quiet fill: table head, code, chip | `bg-background-secondary-default` | black 3% | white 4% |
| Row hover | `bg-background-secondary-hover` | black 5% | white 6% |
| Selected row, selected nav item | `bg-background-tertiary-default` | black 6% | white 8% |
| Text | `text-text-primary` | black 88% | white 90% |
| Second line, label of a value | `text-text-secondary` | black 61% | white 62% |
| Column head, unit, meta | `text-text-tertiary` | black 45% | white 46% |
| Hairline | `border-separator-border` | black 8% | white 9% |
| Control edge | `border-border-button-default` | black 13% | white 20% |
| Accent: links, focus, selection mark | `text-accent`, `bg-accent` | `#0070d6` | `#4fb0fe` |

One accent. It marks a link, keyboard focus and the selected thing. It is never a fill behind
text, never a gradient and never a decoration. Primary buttons are ink, not accent. The row that
is open beside its table has the selected-row fill and a 2px accent mark at its start, and keeps
both under the pointer.

Radius: 5px (`rounded-sm`: chips, keys, menu rows), 7px (`rounded-md`: buttons, fields), 10px
(`rounded-lg`: cards, menus, dialogs), 12px (`rounded-xl`: the content panel only), `rounded-full`
for dots and avatars. One border weight: 1px, in the hairline color. Cards carry the hairline as a
shadow, so a card never also gets a border class. No border in a status color.

### Verdict colors

| Verdict | Badge | Text class | Fill class | In bars and strips |
| --- | --- | --- | --- | --- |
| Pass | `<Badge tone="success">` | `text-verdict-pass` | `bg-verdict-pass-soft` | solid green |
| Partial | `<Badge tone="warning">` | `text-verdict-partial` | `bg-verdict-partial-soft` | solid orange |
| Fail | `<Badge tone="danger">` | `text-verdict-fail` | `bg-verdict-fail-soft` | solid red |
| Running | `<Badge tone="info" live>` | `text-verdict-running` | `bg-verdict-running-soft` | blue, pulsing dot |

The UI shows only runs graded on the model's own output, and runs that are still going. A run
without a verdict (DeepGym's pipeline or a provider failed before or around the verifier), and a
judged one whose error type a provider can cause as much as the model (`policy_sandbox_failure`,
`desktop_action_failure`, `capture_provider_failure`), is left out by the API: out of every list,
count, chart and filter, and its own page answers as an unknown id does: a plain "Run not found",
with no error, even on a page that showed it while it ran. Nothing is deleted: the run stays on
disk, and `deepgym traces scan` and `deepgym traces export` read it. So no page has a
"No verdict" option, column, card or count, not even one at 0, and a pass rate is "passed of
judged". A trace the API opens before it has a result is a job's episode still running: it reads
Running, never no verdict, a 0 or a fail. If a page gets a run without a verdict all the same, it
draws it neutral and hatched (`text-verdict-none`, `bg-hatch`: diagonal lines on a quiet gray
fill), never as 0 and never red.

A verdict's reason (`patch_apply_failed`, `timeout`) follows its badge on the same line, in mono.
It never wraps and never breaks inside a word: a table row keeps its height. Where it does not fit
it is cut with an ellipsis, and hovering it shows the whole of it. In a table the badge and its
reason have a cap, since a table cell is as wide as its text: without one a long reason takes the
name's room and then pushes the table out of its card. The cap is the table's width less what the
rest of a row keeps: its name, its other cells and the verdict cell's insets. In a table narrower
than 40rem that is 13.5rem, a name of 11.75rem and the insets. From 40rem, where the other columns
are back, it is 27.5rem, and the two never take more than 35% of the table. The cap is never less
than the widest badge: the reason gives way, never the verdict. Those numbers suit a table like
Runs. A table whose rows keep more or less says how much on its verdict column, with
`--verdict-rest`: Episodes has long names and a score beside them, so a row keeps 18rem there and
31rem from 40rem, and the eval list on a run's page has no score column, so a row keeps 10.75rem.
The whole reason is on the run's own page.

A QA pass stands only if a check tried a shortcut. A report stored as a pass whose shortcut checks
were all skipped is shown as inconclusive, never as a pass, and counted that way (`gateVerdict` in
`components/qa/gate.ts`). Its row names the skipped checks (`Skipped: stub_fails, hack_resistant`)
as the reason. So does the row of a report that `deepgym qa` itself left inconclusive because its
attacks were skipped and no control that must earn nothing ran in their place (`shortcutGapReason`).
The gate marks that on the report's controls check (`no_shortcut_control`), and the UI reads the
mark, never the details text, so such a report saved before the gate set the mark names no skipped
check. Neither does a report that is inconclusive for any other reason, such as a control that ran
and could not decide, or a gym that could not start. Where the badge ends the row, as on the QA gate
card, the reason stands before it, so the badges stay in one column.

Where checks could not decide, the reason is the first one's: the `reason` the gate wrote on it,
never what the runs printed, which can be hundreds of lines. It takes one line in the QA list
(`ReasonLine`) and two at most where a report opens (`Headline`), at any width, cut with an ellipsis.
All of it is in that check's details, so both lines name the check: a list after the reason, since
its row opens the report, and a headline before it, where no width cuts the name (`QA inconclusive,
see reference_passes: ...`).

A run of QA that only the sandbox provider kept from deciding replaces no report. The verdict before
it stays, and a sentence beside it says so (`outageNote`): at the end of the reason in the QA list,
and under the headline where a report opens, there whole at any width and after the verdict's age.

An environment counts as checked when a check ran for it: one the gate skipped was not, and neither
was one without a report. The QA page says the skipped ones beside that count, so it adds up with
the filter ("32 of 231 checked, 5 skipped"). A trace's own checks are its Trace audit; "QA" is the
gate an environment passes.

A leaderboard ranks by the score as it prints it (`sharedRanks` in `lib/rank.ts`): rows that read
the same score share a rank, and the next rank counts them all (1, 1, 3).

## 3. Type

Geist Sans for everything, Geist Mono for ids, hashes, code and paths. Numbers in tables and stats
use tabular figures and stay in the sans face. Sentence case everywhere; no uppercase labels and
no wide letter spacing.

| Level | Class | Size / line | Weight | Use |
| --- | --- | --- | --- | --- |
| Page title | `text-page-title` | 14 / 20 | 600 | the one `h1`: the last crumb in the top bar |
| Section title | `text-section-title` | 13 / 20 | 500 | `h2`: section head, the same as a card title |
| Body | `text-body-regular`, `text-body-medium` | 14 / 20 | 400, 500 | nav, controls, prose |
| Row | `text-body-2-regular`, `text-body-2-medium` | 13 / 18 | 400, 500 | table rows, lists, card body |
| Label | `text-caption-1-regular`, `text-caption-1-medium` | 12 / 16 | 400, 500 | field labels, column heads, meta |
| Group label | `text-section-label` | 12 / 16 | 500 | sidebar groups, in tertiary text |
| Micro | `text-caption-2-medium` | 11 / 15 | 500 | counts and keys; never a sentence |
| Stat value | `text-stat-value` | 20 / 24 | 500 | the number in a stat: the largest text in the app |

One size per level. `text-title-*`, `text-headline-*`, `text-display-*` and `font-display` are not
used in the app. Hierarchy comes from weight and color before size.

## 4. Density and layout

- **Full width.** App pages use the whole panel. No `max-w-*` on a page and no centered column.
  Page padding is 16px.
- **Frame.** Sidebar 240px on the shell color. Content is one inset panel with a 12px radius and a
  hairline. Top bar 44px: breadcrumbs on the left, the page's actions on the right. Actions in the
  top bar are small (`size="sm"`, 24px, the height of the range control), the primary one
  included: the page's content leads, not its button. A page with sub-views has one tab row (36px)
  under the top bar. There is no title block. A page's one-line description sits in the top bar
  after the crumbs, in quiet text, and gives way first when the bar is narrow. `PageHeader` in
  `components/ui/page-header.tsx` is that bar.
- **Rows.** Table rows 36px (32px in a compact table), 13px text, hairline between rows, no zebra.
  The first and the last cell of a row are inset 16px, so a table in a card lines up with the card
  title. Nav rows 28px with a 16px icon. Controls 28px (24px small, 32px large).
- **Cards.** One style: the vendored card, 16px padding, 10px radius. No card inside a card; inside
  a card use hairlines.
- **Stats.** Headline numbers are a row of small cards (`MetricStrip`), four at most on an
  overview. Each is a label, a 20px value and one quiet line. The row breaks evenly: four cards
  are one row or two rows of two, three are one row or a stack, never three and one. Past four a
  card is at least 9rem wide and the row wraps as it fits.
- **Summary cards.** A card that sums up another page names a few rows and links to all of them
  with `AllLink` (`components/ui/all-link.tsx`): where it lists only some, the link says how many
  of how many beside it (`10 of 31`, then `All reports`). It has no pager. A count beside a bar or
  a list says what it counts (`latest 40`), and two cards side by side end on the same line.
- **Gaps.** 8px inside a group, 12px between cards, 16px between sections. The gap between groups
  is always at least twice the gap inside one.
- **Empty.** An empty section is one line that says what is missing and offers the next action.
  It never holds half a screen. The whole-page empty state is only for a new install.
- **Loading.** Skeleton rows where the rows will be. Nothing jumps when data arrives.
- **Long logs.** A log of up to a million characters, each line counted as 50 more, is on the page
  whole. A longer one (`LongLog`) gives no text more than most of the window, so the next one is in
  reach, and opens each at its end, where a test run says what failed. A text too long to lay out at
  once is in pages. The page says which lines of how many it shows, and all of them can be copied or
  downloaded in one press. Below a page of sections it says when the log goes on. A folded text
  (`ExpandableText`), such as the verifier's output in the Grade tab, has only its beginning on the
  page. One too long for the page opens in the same pages.
- **No idle controls.** A control that can change nothing on the screen is left out, not shown
  disabled: the step timeline offers its zoom only once the steps outgrow a track.
- **Folded code blocks.** A code block measures itself, so the browser lays out even one inside a
  closed fold. It is drawn only while the fold is open, as a step's raw JSON and the calls of a
  build's session are.
- **Columns as tall as their content.** Two columns side by side start level and end where their
  content ends (`items-start`): a short block is never stretched to match a tall neighbour.
- **Check.** At 1440x900 the first screen shows useful data in at least 80% of the panel.
- **Small screens.** At 390 the sidebar becomes a top bar: the wordmark, the page's name on the
  menu that holds the nav, then the page's actions, search and the theme switch. That bar names a
  top-level page and takes its actions (`PageHeader` puts them there), so the page's own row is
  given up and no second bar stands under the first. The bar has room for one short button. A
  control that filters the page, like the range control, is the first row of the page on a phone
  instead (`usePhone`, `fullWidth`). A detail page keeps its row: its trail and its actions. A
  split view stacks: steps first, inspector below them. There a click on a tab also scrolls to its
  content, which starts near the end of the window (`useTabInView`).
- **Narrow tables.** A table measures its own width, not the window's, so the same rules hold on a
  phone, in a split view and in a card beside another card. It keeps the name and the verdict in
  view and never scrolls sideways to them: give the name column `NAME_CELL` (it takes the spare
  room and a long name is cut with an ellipsis, the full name in its tooltip), and mark the
  columns that can go with `meta.hideBelow` (`'40rem'` or `'56rem'`). The other columns then need
  a least width (`min-w-*`) or text that cannot wrap. Never hide a verdict.
  A verdict's reason is cut to the room a table has by itself (section 2). That room counts on a
  narrow table keeping the name and the verdict: a table that keeps another cell or a long name,
  as Episodes does, or less, as the eval list does, sets `--verdict-rest`, and one that keeps a
  wide column, as the catalog keeps its QA gate, leaves the reason out there.
  A table with a Details column of long text takes its name column from `nameWithDetails` and its
  Details cells from `DETAILS_CELL`: with
  room the details have the spare width, and where that column is left out the name takes the
  room and says the details under it, whole and wrapped. Where each row's details are one line, as
  in the QA list, the cells are `LINE_CELL`, and the line is cut under the name too.
  Every line of a name in a table is a `NameLine`: a row's name (`environmentColumn`,
  `nameWithDetails` and every name cell written by hand), who made attempts (`SolverName`, and an
  environment's leaderboard) and the environments under a leaderboard row. It is cut with room,
  and wrapped and whole in a table from 20rem to 40rem wide, since cut names that start alike read
  alike and a phone has no hover to read the tooltip. Wrapped, a line breaks after a `_`, `-` or
  `/` before it breaks inside a word. The lower bound is the leaderboard's, whose line has room for
  a few letters below 20rem. Below it every such line stays on one line: a leaderboard's rows that
  start the same read the same there, and the Task sets list scrolls sideways under a long name. A
  short id (section 5) is not a name, and neither is the catalog's second line, which sets the id
  in mono among words. A name that is a link has its `NameLine` inside a block `TextLink`.
  A table that sets neither still scrolls inside its own box. Only a table given `pageSize` or
  `serverPaging` has a pager.

## 5. Structure

- **Sidebar.** Plain groups with a sentence-case label; a row is an icon and a word, nothing else.
  Overview first, then Build (Environments, Task sets, and Builds once its pages land), Evaluate
  (Jobs, Traces, Runs, Episodes), Resources (QA, Sandboxes). A group is never named after a page
  in it (`lib/nav.test.ts`). Keyboard hints are not shown on rows:
  a row's shortcut is in its tooltip, and the rows show their second key for a second after `g`
  is pressed. In the command palette only the highlighted row shows its shortcut.
- **Sidebar header.** The layout is fixed. From the top: the "DeepGym" wordmark in the pixel
  face, the search field with its key hint, then Overview, then the Build group label. Nothing
  else goes in the header.
- **No announcements.** No announcement or changelog card, no stack of notices and no
  getting-started progress widget, in the sidebar or anywhere else. A new install gets its first
  steps as the Overview page itself (four commands, `GymSteps`), and they give way to data as soon
  as there is any. The same steps stay one press away under Environments, Add environment.
- **Every detail is a page.** A run, trace, job, environment, QA report, build or sandbox opens as
  its own page with its own URL. Back, forward, refresh and a pasted link all work. No drawers and
  no side sheets, on any screen size. A popover is fine for a small fact.
- **A list that opens its pick in place** (Episodes). The pick is part of the URL and has the
  page: the top bar names it, and its first crumb leads back to the list with the filters kept.
  The list stays beside it only where the page is at least 88rem wide, as a 22rem rail with the
  open row marked (`currentId`). Narrower than that the list would squeeze the pick, so it goes.
  On a desktop such a page opens on its newest item, once: a list of one row would leave the
  page empty. A phone, and a list with a filter in the URL, open on the list. A pick made in the
  list adds a history entry (`'push'` on the setter of `useQueryParam`), so Back leads to the
  list; the item the page opens by itself stays in the page's own entry.
- **A list of what is live is followed by what has been** (Sandboxes). A sandbox lives for one
  run, so the list of live ones is often empty. Under it the page counts every solution run so far
  by the provider it ran on (`HealthTable`), from real runs only: a provider with no run has no
  row. A model's runs are not counted there; the Runs page lists them with their provider. Then it
  lists the newest eight solution runs with their provider and links to the rest. Before the first
  solution run the count says so in one line and the list is left out: two empty cards would say
  it twice.
- **Breadcrumbs and tabs.** Breadcrumbs name the path (`Task sets / Web research / Batch run`).
  Tabs across the top switch the sub-view and are part of the URL.
- **Lists.** One filter row above the list: a status filter with counts, then selects, then search,
  with the grid or list toggle at the end. Filters are part of the URL.
- **Trace lists** can be a card grid of the card a job's run has (`TraceCard`): the screen on a
  desktop, the model and the environment as the trace's own page names them (`traceTitle`, no ids
  or class paths), step count, verdict badge and age.
- **Computer-use trace.** The step list on the left: each row is what the step did in plain
  words, what the model said before it and the screen it left, with a Grid view of every screen.
  On the right the screen of the selected step (after the action; Before is a small toggle) over
  a filmstrip of thumbnails. The list is the one way to move and holds the one step counter.
- **Trace tabs.** Five at most, from Screen, Step, Files, Grade, Logs and Info. Screen shows only
  with screenshots, and Files only when there are files to show or a desktop run's files could not
  be listed, which it says as a plain note. A desktop run's disk listing is the list and the
  count when there is one (it holds what the file tool wrote, which follows it under its own
  heading); without one, the files written with write_file. A trace with both has its logs at the end of Info, with
  no Logs tab. Timing is the end of Info.
- **Names, not ids.** A row shows the name a person gave the thing. With no name it shows the
  first 8 characters of the id in mono; the full id sits in the tooltip and on the copy button
  beside it (`CopyButton` in a `RowControl`), which is how a touch screen reaches it.
- **Always shown where it applies:** per-check results, the QA gate (reference passes; empty and
  shortcut answers earn nothing), step rewards, provenance hashes.

## 6. Icons

- Icons are allowed in three places: sidebar rows, a few action buttons (copy, play, download,
  open, close, more, explain), and status marks.
- No icon on a heading, stat, card title, empty state, list row or label. No decorative icon.
- A status mark stands beside a status color. A neutral note or hint is plain text: no info icon.
  The explain button is the `InfoTip` (section 1): it opens what a column head or a figure
  measures, and nothing else has an info icon. A name that explains itself is an `ExplainedName`.
- One set (Remix Icon, line variant), 16px in the nav, 14px inline, in `text-text-tertiary` or the
  color of the text next to it. An icon is colored only when it is a status mark.
- An icon-only button uses the icon button part, so it always has a label.

## 7. Brand

The one brand mark is the wordmark "DeepGym" set in Geist Pixel Square
(`components/shell/logo.tsx`, class `font-pixel`), the same as on deepgym.io. It sits in the
sidebar header, and in the top bar a phone gets in place of the sidebar: every screen size shows
the same mark. Nothing else on a page uses the pixel face.

The browser tab is the one place with a short form: `app/favicon.ico` is "DG" in the same face,
white on a dark tile, at 48, 32 and 16px. It is a picture, drawn from the same font file as the
wordmark. Do not rebuild it in markup, and do not use "DG" anywhere on a page.

## 8. Do and do not

| Do | Do not |
| --- | --- |
| `<Badge tone="success">Pass</Badge>` | a green border, a green row, or a second colored badge on the same row |
| the runs the API lists: graded on the model's own output, or still running | a "No verdict" option, column, card or count, even at 0 |
| `75%` with `3 of 4 judged` under it | `0%`, `0.00` or a red mark for a run that was not graded |
| `web-research / reference` then `a1b2c3d4` in mono | `0b9f6c1e-52f4-4a8e-9d57-1f3c6a2b7e90` as the row label |
| `<h2 className="text-section-title">Recent traces</h2>` | an icon before the heading, or `text-title-2-semibold` |
| a 36px row with the name, verdict, model and age | a 64px row with one fact in it |
| `No runs yet. Run the QA gate` on one line | a 300px panel with an icon and "No data" |
| a link to `/traces/detail/?id=...` | a drawer that opens over the list |
| `<Tooltip content="Overview" shortcut="G O">` on the row | `g o` printed on every sidebar row |
| `<IconButton icon={<RiFileCopyLine />} label="Copy id" />` | a bare icon inside a `div` with `onClick` |
| `className="grid gap-3"` between cards | `mx-auto max-w-[1440px] px-8` around the page |
| four first commands on a new install's Overview | a "Getting started, 13% done" card, a changelog card or a stack of notices |
| four stat cards in an even row | six numbers squeezed into one strip, or three cards and one alone under them |
| ten rows, `10 of 31` and `All reports` on a summary card | a pager inside a card that sums up another page, or a short list that passes for the whole |
| on a phone, the name cut with an ellipsis and its verdict beside it | a table that scrolls sideways to reach the verdict |
| `<Button size="sm">New run</Button>` in the top bar, level with the range control | a taller button there, which outweighs the page under it |
| a record's text as recorded, in props and state, for copy buttons and requests; the page filter in `lib/account` shows it as `~/work/gym` and `<user> staff`, and code that cuts a text short or splits it into pieces hides the account first (`hiddenOnPage`), as `NameLine` does, and marks the element that holds the pieces (`HIDDEN_ALREADY`) when a piece read alone could hide a word the whole did not | text changed for the screen before it reaches a component, a cut or a split that can leave `/Users/an...` on the page, or a page of its own that leaves out the filter in `Providers` |
| `text-text-secondary` for a label | `text-neutral-500`, `text-[13px]`, `dark:text-white` |

## 9. Demo data

`python scripts/console_demo.py` (run in `deepgym/`) fills `~/.deepgym/demo`, or the folder given
with `--out`, with real local runs: the QA gate on every built-in gym, then each gym's control
answers (reference, empty, shortcut) scored through the same runner the UI starts runs with. No
model, Docker or network call; about a minute. It prints the command that opens DeepGym on that
folder. A gym the gate cannot judge on the machine is skipped with its reason. One drill gym with a
stalling verifier gives a run with no verdict, which the UI leaves out. The one computer-use
sample is a fixture and is labelled "demo fixture" in the data. `--trace LOG NAME` replays an episode that was recorded for
real in its place: the event log `dg.trace` wrote is copied as it is and listed under `NAME`.

For screenshots, start the seed and the server with an empty folder as `HOME`, so only the
built-in gyms and the demo data show.

## 10. Review checklist

Check every screen against these before it ships. Each has its rule in the section named.

1. No keyboard hint is printed on a sidebar row. Hints show in the command palette, in a row's
   tooltip, and for a moment after `g` is pressed; the shortcuts themselves keep working
   (section 5).
2. No drawer or side sheet: every detail is a page with a URL (section 5).
3. No wasted space: full width, 36px rows, 16px page padding, one-line empty sections, and the
   80% check at 1440x900 (section 4).
4. Icons only on sidebar rows, a few actions and status marks (section 6).
5. No announcement or changelog card, no notification stack and no getting-started progress
   widget; the parts for them are not vendored (section 5).
6. The sidebar header keeps its fixed layout (section 5).
7. At 390 every table shows its name and its verdict without scrolling sideways, nothing is cut
   off without an ellipsis, and the one top bar carries the wordmark and a top-level page's
   actions, with no second bar under it (sections 4 and 7).
