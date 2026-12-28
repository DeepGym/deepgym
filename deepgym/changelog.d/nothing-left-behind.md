### Fixed

- On Linux, a run in local mode whose start was cut off by its limit could leave a `bwrap` process behind, since 0.5.0. Such a process uses no CPU, but it stays until the computer restarts. With many runs at once and a very short `timeout` it was up to 5 for each 100 such starts. Now none is left. To see whether you have old ones, look for `bwrap` in `ps -eo pid,etime,comm` while no run is going on.
