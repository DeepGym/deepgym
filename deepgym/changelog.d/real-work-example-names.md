### Changed

- Messages, docstrings, docs and generated files name real gyms instead of the bundled starter examples. A gym name that isn't snake_case is pointed to `my_gym`, the Axolotl config generator's usage comment builds rows from `local/my_gym`, and the quickstart notebook and `examples/run_example.py` score fixes for the `oss_python_fixes/split_after` bug. The built-in environments page counts the four small file, git, HTTP and CSV tasks among the starter examples instead of listing them as gym families.
- The quickstart notebook lists the built-in gyms without the starter examples, as the DeepGym UI does. Its cell on the benchmark import scripts is gone: those scripts run only from a clone of the repository.
- `examples/run_example.py` ends with how many cases passed.

### Fixed

- The quickstart notebook's environment list and Gymnasium cells no longer raise: the list is sorted by each entry's path, and `DeepGymEnv` gets the environment and a `DeepGym` client. A case with no summary prints its id alone, not followed by an empty one.
