### Fixed

- `deepgym qa --approve` and `deepgym build --repair` no longer fail when git changes the gym folder's own `.git` while they copy the folder. They leave it out of the copy, as approvals never counted it. An approval that holds still holds. A `.git` that is a link, or holds one, no longer stops an approval.
