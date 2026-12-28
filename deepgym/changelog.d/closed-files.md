### Fixed

- **Does a verifier of yours close its stderr, with `sys.stderr.close()` or `os.close(2)`?** Some right answers scored 0 then. All of them score as they should now:
  - Since 0.8.23, an answer got 0 if one of its cases reached its time limit. With 19 right cases of 20, that is 0 instead of 0.95.
  - Since 0.8.20, in a gym with patches, a right patch was refused if the header of a hunk counted its lines wrong.
  - With `os.close(2)`, every right answer got 0 in a gym that uses `load_files`. That is older, and `deepgym qa` shows it, as the reference got 0 too.

  The common ways to silence stderr were always right: `sys.stderr = None`, `sys.stderr = open(os.devnull, 'w')` and `sys.stderr = io.StringIO()`. If you kept the results, grade the answers again whose `output` has `I/O operation on closed file` or `Bad file descriptor`, and the patches that were refused.
- A verifier in script mode that writes its verdict to a copy of its stdout may close stdout, or all three standard files, before the answer first runs. Right answers lost points or got no verdict there.
