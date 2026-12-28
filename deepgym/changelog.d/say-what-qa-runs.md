### Added

- While `deepgym qa` runs the inputs of answers, it shows which one runs and for how long, such as `Running mine/off_by_one.py (0:00:02)`. In a file, each gets a line when it starts. One that never ends takes twelve minutes or more, and nothing was shown all that time.
- `DeepGym.run_batch` takes `watch`, a function that is called with each output and gives back a context manager. DeepGym enters it when that output starts to run and leaves it when the run has ended, so you can show what is under way.
