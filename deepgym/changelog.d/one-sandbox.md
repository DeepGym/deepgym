### Changed

- As in Docker, an answer in local mode on Linux can't start a sandbox of its own now. A program that does so by itself, such as Chromium, needs the option that turns that off: `--no-sandbox`. This holds on ARM64, and on x86-64 from Linux 5.16 on.
