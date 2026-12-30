### Fixed

- **The Logs tab of a very long run no longer fills the browser's memory.** It laid out the whole log at once, and 41 MB of CLI events took more than 4 GB. A log of about a million characters, or of many thousand short lines, is now shown in pages. Each text in it opens at its end, where a test run says what failed, and says which of its lines are on the page. One click copies or downloads all of them. The browser's own search finds only what is on the page, so download the log to search all of it. A shorter log looks as before.
