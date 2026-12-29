### Added

- DeepGym's tests pass on Python 3.13, 3.14 and 3.15 too, and PyPI lists these versions now.

### Fixed

- On Python 3.14 and later, a tool call could end in a `RecursionError` if its record was nested tens of thousands of levels deep. The record is now kept as text, without the credentials.
