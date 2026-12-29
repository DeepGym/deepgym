### Fixed

- In Docker, each run, check or session left a volume behind if its image declares one, as `postgres` does. All that was written there stayed on your disk. Now the volume goes with its container. Volumes from before are still there: `docker volume ls --filter dangling=true` lists all that no container uses, also those of other programs.
