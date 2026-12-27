### Fixed

- In a container with a CPU limit, such as one started with `docker run --cpus=1`, `deepgym qa` in local mode has as few runs going at once as that limit asks for. It counted every CPU of the machine.
