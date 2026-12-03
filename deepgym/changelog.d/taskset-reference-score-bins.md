### Added

- `GET /api/tasksets/{id}/tasks` returns `reference_score_bins` for each environment: the judged runs of the reference solution per score tenth. They are counted in `score_bins` too, so `score_bins` less these is what models and pasted solutions scored. Before this a page could take the reference out of the histogram only when its totals settled which tenth its runs were in.
