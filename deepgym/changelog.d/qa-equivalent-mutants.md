### Added

- `deepgym qa --mutants` takes marks for equivalent mutants. A mutant that behaves like the reference on every input the task allows can be marked by its id in `equivalent_mutants.json` beside the verifier, with a one-line reason. The report lists it as `equivalent (marked)` with the reason, and it counts neither way. A mark on a mutant the verifier kills, or on no mutant, is listed as stale. Before, the only way out was `# pragma: no mutate`, which leaves out every edit of a line.

### Fixed

- The mutation check names each survivor with its id, as in `line 6: < -> <= [72ec5f7e6393]`, and two edits of one line that read alike by line and column, as in `line 4 column 20: off-by-one 1 -> 0`. Before, two such survivors had one name.
- The shipped `coin_change` passes its own `deepgym qa --mutants`. Its four surviving mutants behave like the reference and are marked equivalent. Before, it failed with 24 of 28 mutants killed.
