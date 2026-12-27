### Changed

- In local mode, `deepgym qa`, `deepgym check` and the gate of a build have at most two runs for each CPU going at once. Before, it was ten on any machine, and four mutants. On a machine with one CPU a right answer got a tenth of it then, and a heavy case could run out of time. From five CPUs on nothing changes.
