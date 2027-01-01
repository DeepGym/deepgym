### Fixed

- `deepgym screen` leaves no report behind if you stop it, or an error ends it, before any task has all of its attempts. Until now a file with only its first line stayed, and the same command then ended with "Output already exists". It also no longer shows the attempts that Ctrl-C has ended as `no verdict`.
