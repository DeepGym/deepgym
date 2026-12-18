### Fixed

- The `data_pipeline` verifier now fails a script that keeps the row aged 30 or drops the row aged 31, and one that writes any header but the input's `name,age,city`, in that order. Its input has those two rows now, so a correct script writes 7 rows and prints 7.
- `deepgym qa ENV --mutants` now passes for `data_pipeline` and for `rotate_array`, `group_anagrams`, `longest_consecutive`, `climbing_stairs`, `longest_common_subsequence`, `house_robber`, `binary_search`, `merge_intervals`, `level_order_traversal`, `matrix_spiral`, `file_organizer` and `python_sorting`. In those twelve, each mutant that still passed acts like the reference on every valid input, so it is marked in `equivalent_mutants.json` beside the verifier, with its reason.
