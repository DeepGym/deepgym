### Fixed

- An answer that is being graded when DeepGym is stopped by a signal to all of its processes, as with `systemctl stop`, gets no score on a very busy computer either. There it could still be scored 0.
