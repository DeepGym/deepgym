### Fixed

- **DeepGym says how to repair an `e2b` package that is installed but can't be imported.** An update by `pip` to `e2b` 2.68.1 leaves it so if 2.68.0 or an older one was there, with `cannot import name 'Timestamp' from 'protobuf.wkt'` or `No module named 'protobuf'`. `pip check` finds nothing wrong. DeepGym said only that `mode='e2b'` needs its SDK, and the command that it named changed nothing. This one repairs it, and is also the safe way to update:

  `pip uninstall -y protobuf-py protobuf-py-pure && pip install -U e2b`

  New installs and updates by `uv` are not concerned.
- **If two processes start on the same image at E2B at the same moment and the `e2b` package is older than 2.65, the error says what to do.** One of the two ends without a verdict, with `SandboxError: E2B build requested ...: 400: build is not in waiting state`, `superseded by a newer one` or a similar answer, also if the image had been built before. The entry in 0.8.29 left out that its fix needs `e2b` 2.65. Update with the command above. With Python 3.10, which has no newer `e2b` than 2.55, start such runs one after the other, or all of them in one process.
- `e2b` 2.56 to 2.62.0 can leave a run without a verdict if E2B loses the stream of a command that printed more than about 500 KB. Update these, too.
