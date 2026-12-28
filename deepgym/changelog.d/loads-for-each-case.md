### Fixed

- A verifier that calls `load_solution` or `load_files` anew for each case could run out of memory, processes or open files, as each module ran until the end of the run. So right answers scored 0 or lost cases. In our trials with a small answer, 35 cases were too many on E2B and 170 in Docker. In local mode it was 124 on a Mac and 508 on Linux. Fewer are too many if many runs go at once, or if the answer imports a big package such as pandas.
- Now a module ends when the verifier loads the next one, unless it still keeps something of it. If an earlier module has started something that must go on, such as a server, keep that module in a variable.
- If your verifier loads the answer for each case, grade again each answer that lost points. Some of the runs say `(exit 137)` or `could not start the solution again`. If you have exported such a gym to Harbor, export it again.
