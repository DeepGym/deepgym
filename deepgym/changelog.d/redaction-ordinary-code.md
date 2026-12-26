### Fixed

- Recorded runs keep most ordinary code and words readable. A line such as `d = pathlib.Path(sys.argv[1])` was recorded as `d = [REDACTED]`, and a word that was taken for a credential once was hidden everywhere in the run. Runs recorded before keep their marks, since what stood there was never saved.
