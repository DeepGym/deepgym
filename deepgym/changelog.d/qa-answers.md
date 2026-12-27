### Added

- `deepgym qa ENV --answers FOLDER` grades answers that somebody wrote without seeing the verifier, a file for each. One named `right`, `right_1`, `right_2_other_way` and so on is meant as right, and any other as wrong. If the verifier disagrees with one, QA is inconclusive and names it. DeepGym keeps the answers beside the report and grades them in each later `deepgym qa` of the environment, also after its folder was moved.
