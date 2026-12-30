### Fixed

- **The Grade tab of a run with a very long verifier output no longer fills the browser's memory.** The whole output was on the page even while it was folded, and 5 MB of it took more than 4 GB. A folded text now has only its beginning on the page. If it has more than about a million characters, "Show all" opens it in pages, as in the Logs tab: at its end, with a button that copies all of it. A long tool output in the Step tab of a CLI agent's run is shown the same way. A shorter text looks as before.
