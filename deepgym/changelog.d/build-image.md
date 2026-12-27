### Added

- `deepgym build --image NAME` builds a gym whose code needs packages: they are in the image. The build tries the image before the agent starts and writes it into the gym, where `deepgym run`, `deepgym check` and `deepgym qa` find it with the same `--mode`. With `--mode e2b` the name is the id of a template.

### Fixed

- A build with `DEEPGYM_CONTAINER_IMAGE` did not write the image into the gym. Without the variable a later `deepgym qa --mode docker` ran the gym in the plain image, where its packages are missing.
