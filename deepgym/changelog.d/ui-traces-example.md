### Fixed

- The script on the empty Traces page runs as pasted. It records a short invoice task with its own environment and a scripted agent on this machine (`mode='local'`): the agent writes the sum of the amounts in `invoices.csv` to `total.txt`, and the grader passes only that sum. Before, it loaded the `todo_list` desktop gym in a cloud sandbox, called an undefined `policy`, and named `Qwen/Qwen3-8B`, a model that reads text only and so cannot see a desktop.
