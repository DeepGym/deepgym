### Fixed

- `build.log`, in which `deepgym check` keeps E2B's log of a Harbor task's build, now hides what looks like a secret, as traces do, such as the value of `ARG DB_PASSWORD=...`. One from an earlier check still shows it, so check the task again or delete the file before you pass it on.
