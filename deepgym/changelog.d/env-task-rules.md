### Fixed

- The `data_pipeline`, `merge_intervals` and `group_anagrams` tasks now state what their verifiers check. `data_pipeline` asks for the input's columns in the same order and no other column, such as an index column or an empty one from a trailing comma. `merge_intervals` says each interval's start is at most its end. `group_anagrams` no longer asks for sorted groups: its verifier takes the groups, and the words in each group, in any order.
