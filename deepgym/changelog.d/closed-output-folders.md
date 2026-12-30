### Fixed

- **Since 0.8.28, a right answer to a Harbor task with a collect hook scored 0 if the hook put its output into a new folder that only the hook's own user can enter,** as after `umask 077; mkdir /srv/state`. You find these results by `Failed to archive` and `Permission denied` in the `output`. Grade their answers again.
