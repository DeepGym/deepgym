### Fixed

- On Python 3.14 and later, a run of an agent CLI could end in a `RecursionError` if one line of its output was JSON nested tens of thousands of levels deep. DeepGym now reads JSON to 10,000 levels there, as on Python 3.13, and keeps anything deeper as text.
- A judge model's reply, a rubric or a row from the Hub that is nested too deep to read now gets the usual error for text that is not JSON. Until now it ended in a `RecursionError`, on every Python.
