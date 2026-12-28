### Fixed

- **Do you grade many answers at once, with a short `timeout` or with a script for each case?** Then right answers no longer lose their score because the machine is busy. The `timeout` of a run counts only the time in which the answer could work: not the start of its process, and not what it waits for a CPU. With 64 runs at once on 8 CPUs, a `timeout` of 2 seconds and 8 scripts in each run, 9 of 192 right answers got full marks, and now all of them do. One run alone takes as long as before. [When a start does count](https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md#time-limits), and for how long a run is put off, is in the guide.
- With 64 or more runs at once on 8 CPUs, an answer that only slept could get full marks although it took up to a second longer than its limit. Now it scores 0.
- On a busy machine, a verifier that loads the answer more than once could cut a later start off although the run had time left. A right answer then scored 0. Now that start goes on.
- A run that is out of time between two calls says so on `stderr`, with the seconds that it had.
