### Added

- A gym whose reference is a patch can mark a broken version that behaves like the reference, in `equivalent_mutants.json` beside its verifier, as other gyms can. `deepgym qa --mutants` names each version that got through with its id, counts a marked one neither way, and lists it with its reason. A mark does not hold there if a case shows another result for the version than for the reference, or if its cases cannot be compared, as when it crashes in one. Before, one version that behaves like the reference failed the gym.
- For every gym, `deepgym qa --mutants` says in which file to mark such a version, and names the marked versions for which a case shows another result than for the reference.

### Changed

- `deepgym build`, when it ends, and the page of a build in the DeepGym UI ask you to read the reasons in `equivalent_mutants.json` too before you approve a gym. They named only `verifier.py`.
- `deepgym qa --mutants` lists each marked version on a line of its own, after "4 more are marked as behaving like the reference, so they don't count". They stood in one line, after "4 equivalent (marked)". An id that is given twice in `equivalent_mutants.json` fails the check. The last reason counted.
