### Fixed

- **A right answer to some problems of MBPP, MBPP+ and HumanEval+ got less than full marks, or no verdict.** In MBPP+ these are 2, 7, 88, 111, 124, 137, 140, 232, 252, 300, 404, 558, 579, 581, 590, 737, 769, 787, 794 and 798, in HumanEval+ 32, and in MBPP 124. Run `python scripts/import_evalplus.py` again to get the new verifiers. `python scripts/import_mbpp.py` now leaves out MBPP 367, where a right answer can't pass, and imports 499 problems. Pass rates on all three sets move a little with this, so measure both sides of a comparison with the same version of DeepGym.
- A verifier can give an answer a complex number, and gets one back as a number. Giving one was an error, and one that came back was only a handle.
- A verifier finds a function of the answer whose name begins with an underscore, as in `sol._sum([1, 2])`. `dir(sol)` leaves such names out.
- If a verifier sets an attribute on an object of the answer, as in `node.left = 1`, the answer's own object does not get it. `deepgym run` and `RunResult.stderr` now say so, once for each name.
