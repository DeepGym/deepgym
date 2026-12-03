### Changed

- `POST /api/jobs` refuses a job of more than 100,000 episodes, its environments times its repeats, with 422. `repeats` had no upper limit, and the server holds a job whole: every episode is queued when the job starts, about 2 kB of memory until it runs, and is sent with each read of the job. Queuing a million episodes took about 2 GB. Run a larger experiment as several jobs, one after another: the limit is per job, and the queued episodes of jobs waiting at once add up.
