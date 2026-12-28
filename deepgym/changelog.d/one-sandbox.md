### Changed

- As in Docker, an answer in local mode on Linux can't start a sandbox of its own now. A program that does so by itself, such as Chromium, needs the option that turns that off, `--no-sandbox`. Playwright passes it by default. This holds on x86-64 and ARM64.
