### Fixed

- In Docker and every other sandbox a run has its whole `timeout`. It lost up to a second of it before: with a `timeout` of 1 to 3 seconds, a right answer that needed most of it scored 0 or had no verdict. The same holds for Harbor tasks that you export; export a task with such a short limit again.
