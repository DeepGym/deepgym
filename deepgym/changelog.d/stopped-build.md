### Fixed

- On Linux, a `--headless` build that you stopped with Ctrl-Z now ends as soon as you tell it to,
  with `kill %1` or by closing the terminal. Until now its agent could work on until it was done.
- On Linux, a `--headless` build always ends when you close its terminal. Until now it could stay
  behind for good, without its agent.
