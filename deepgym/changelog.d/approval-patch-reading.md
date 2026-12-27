### Fixed

- `deepgym check` fails an approval made with 0.8.19 or older if the gym's reference or one of its controls is a patch that those versions did not read whole, for example because a hunk's header counts its lines wrong or a blank line stands before a hunk. QA had tested only a part of such a patch. The check names the patch and the hunk. Delete `approval.json`, then run QA and approve again. Approvals of all other gyms hold.
