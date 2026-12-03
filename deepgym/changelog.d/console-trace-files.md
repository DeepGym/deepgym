### Changed

- Console scans (`POST /api/scans`), dataset builds (`POST /api/datasets/build`) and a
  review queue's trace items read each trace as the trace list shows it: its copies in the
  database and the traces directory, merged into the one that got furthest. Before, they
  read the database alone and missed a trace kept only as a trace file. A trace whose
  copies disagree is left out of a scan and a build and reported under `conflicts`; a scan
  that names it, and its queue content, get 409. No copy is picked. Scan and build answers
  gain `unreadable_files`, which counts each trace file left out because it could not be
  read, and a build counts trace files in `counts.unread`: as copies, or as
  `unreadable_trace` when a file was read and did not read in full. The trace list's
  `unreadable_files` now also counts a file it read to merge and left out, which it used
  to log without counting. A scan that names a trace whose only copy is a file that
  doesn't read in full gets 422. A trace file replaced by another trace between the
  listing and the read is counted the same way and never read as the trace it held. From
  Python, `QueueStore.content` needs a fourth argument, the `TraceIndex` whose trace files
  it reads (`TraceIndex(traces_dir())` for the default traces directory).
  `HeldTraces.merged` and `HeldTraces.conflicting` are removed. See `docs/console.md` and
  `docs/review-queues.md`.
