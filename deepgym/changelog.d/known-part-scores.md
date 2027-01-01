### Added

- **`deepgym qa` tries answers whose part score you know.** If your verifier gives part marks, put such an answer into `controls/must_score/`, with its score in front of the name: `0.6_no_unit.py` has to get 0.6 on every run, and `0.5-0.7_short_but_right.md` anything from 0.5 to 0.7. Until now a control could only say full marks, less than full marks or 0. An older DeepGym fails a gym that has this folder. [Controls](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#controls).

### Fixed

- `deepgym settle --as wrong` leaves a control in `controls/must_zero/` where it is. It deleted one with the text of the answer, if you had moved it there after you settled it.
