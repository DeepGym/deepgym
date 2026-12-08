### Fixed

- `POST /api/episodes` now redacts an episode before it stores it, as `record_episode` does, instead of storing its secrets bare, and refuses one that can't be redacted with 422, storing nothing.
