### Fixed

- The advice to install `bubblewrap` on Debian and Ubuntu starts with `sudo apt update`. Without it, a fresh system or container does not find the package. The Quickstart names `python3-venv` too, which `python3 -m venv` needs there.
