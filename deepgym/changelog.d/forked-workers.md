### Fixed

- Does your program fork workers while other threads of it grade, as some trainers do? Such a worker could hang forever on its first run. It no longer does.
- A forked worker has a folder of its own for its local runs. Since 0.4.0 it shared the one of its program: once a worker had ended by `sys.exit`, every later local run of the program ended with `[Errno 2] No such file or directory: '/tmp/deepgym_runs_...'`, and so did every run of a worker once the program had ended. A right answer that was being graded at that moment could score 0.
