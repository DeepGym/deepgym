### Fixed

- **On Daytona and Apple container, the tests of a Harbor task get the outputs that the agent hands over.** Since 0.7.0 they didn't, so a right answer scored 0. It concerns tasks that declare `artifacts`, give the tests an image of their own, or have the agent leave files in `/logs/artifacts`. Since 0.8.8 it's only those whose tests run with `network_mode = "no-network"` or `"allowlist"`. 0.8.7 could do the same on E2B and Modal, if the tests ran with `"public"`. Most of these results have `Failed to restore` in `output`, but some show only the 0. Grade such answers again.
