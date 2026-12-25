### Fixed

- One `registry.json` in the DeepGym folder that does not read, because it is no valid JSON or you may not open it, no longer leaves eight pages of the DeepGym UI with a bare "Internal Server Error". Overview, Environments, an environment, QA, a QA report, Runs, Traces and a trace now name the file, what is wrong with it and what to do, and so does `deepgym list`. An Overview that is open when the file breaks says why it could not refresh. Any other DeepGym error that ends a request shows its text on the page too, with credentials redacted, and takes one line in the server's log instead of a traceback.
- While such a file does not read, the lists and totals of runs still leave out the starter examples, and only the gyms of that file count as not registered.
- `deepgym register` names a `registry.json` it can't add to, and `deepgym register --remove` no longer deletes the gym's link before it fails on one.
- The line that says why a table or a card is empty wraps a long path on a phone, and is dark enough to read in the light theme.
