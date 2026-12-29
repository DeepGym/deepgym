### Fixed

- If your verifier starts new processes on the way, as with a `Process` for each case or `Pool(1, maxtasksperchild=1)`, a right answer could get a 0 or no verdict on a machine with far more work than CPUs: a process that began late found the time of the run over. Now all of them go by the same clock. Grade those answers of such a verifier again whose `error_type` is `solution_timeout`.
