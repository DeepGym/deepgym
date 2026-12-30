### Fixed

- On an image whose Node is older than 16, DeepGym replaces a Claude Code or Codex that npm had installed under `/usr/local`, as npm does on other images, and tries a download again that breaks off.
- If a Harbor image for E2B has a Python older than 3.7, as one made from `almalinux:8`, the error says so. Before, it was only `E2B build requested ...: failed to run command: exit status 1`.
