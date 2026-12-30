### Fixed

- **The Step tab of a run with a very long observation no longer fills the browser's memory with its raw JSON.** The closed "Raw JSON" of a step was laid out like an open one, and a step with 5 MB of output took gigabytes. It is now drawn only while it is open, and one of more than about a million characters opens in pages, as in the Logs tab.
