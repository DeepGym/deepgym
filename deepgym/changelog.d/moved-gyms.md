### Fixed

- If you move, rename or copy the folder of a gym, the next `deepgym qa` says there what it would have said in the old place, for example which kept answers have lost their full marks and which cases are gone. Before, that was lost. It knows the gym by what it held in the last run, so change nothing between that run and the next. A repaired copy fails there too as long as the repair has cost an answer or a case, and a question about a settled answer is asked there too.
