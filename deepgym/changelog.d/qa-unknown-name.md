### Fixed

- `deepgym qa NAME` stops when no environment has that name, before it checks any other, and saves no report. It saved a failed report under the name, which marked a gym that ran from a folder of that name as failed in the UI. With `--json` it now prints the error to stderr and nothing to stdout.
