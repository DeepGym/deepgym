Vendored MIT parts, one file per part, under the `LICENSE` in this folder. Each file is kept as its
upstream ships it, so it can be updated by replacing the file. Like `components/base` (BoardUI),
they are excluded from Biome.

A part is here only while a screen imports it: `test/ui-rules.test.ts` fails on one that nothing
imports. `../../DESIGN.md`, section 1, says which part each component type uses.
