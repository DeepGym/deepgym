### Fixed

- On Linux, a run in local mode whose start was cut off by its limit could leave a `bwrap` process behind, since 0.5.0. Such a process uses no CPU, but it stays until the computer restarts. With many runs at once and a very short `timeout` it could be several for each 100 such starts. Now none is left. To see whether you have old ones, look in `ps -eo pid,etime,args` for a line with both `bwrap` and `deepgym_run`, while no run is going on. `kill -9 PID` ends that one; a plain `kill` does nothing.
