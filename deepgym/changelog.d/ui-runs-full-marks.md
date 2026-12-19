### Fixed

- On the run page of a run that passed at 1.00, a case that did not pass no longer reads as failed. It counted for nothing, so it is listed with "not scored" as its verdict and score, as on a trace's Grade tab. A run its verifier failed, whatever its score, and one that passed below 1.00 still show such a case as failed.
