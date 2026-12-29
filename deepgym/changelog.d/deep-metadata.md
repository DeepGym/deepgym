### Fixed

- On Python 3.12, a build or a repair could end in a `RecursionError` if its agent left a `metadata.json` nested more than about 1,000 levels deep. A build now leaves such a file to its checks, and a repair says that it is nested too deep.
