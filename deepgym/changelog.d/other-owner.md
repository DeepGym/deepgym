### Fixed

- `deepgym build` can read a repository that another user owns, as in a Linux container with a mounted folder, once you allow it with `git config --global --add safe.directory FOLDER`. Git advised that before, but the build did not look at it. The build takes over no other setting of yours.
