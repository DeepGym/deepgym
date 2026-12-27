### Added

- `controls/open/` holds answers that the task leaves open. QA names them in the `controls` line and does not grade them. `deepgym qa` of 0.8.21 and older fails a gym with this folder. A first line `# settled by NAME on DATE: WHY` in a control keeps who decided what the answer is, and why. `deepgym build` refuses that line, since an agent can write it as well as a person can.
