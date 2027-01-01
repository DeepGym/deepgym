### Fixed

- **A headless build goes on to its end when nobody reads its output any more**, as after `deepgym build … | head -3`. Its gym gets the last check, and its record and exit code are as always. Until now it stopped at the next line that it printed.
