### Fixed

- A run that is not graded after the 150 s of an OpenRLHF request scores 0 only if the model's code had at least 130 s of them to itself. If more than 20 s went to waiting for a slot or to making fresh sandboxes, the sample gets `infra_failure_score`. Since 0.8.18 a run can wait longer than 150 s for E2B, so a right answer could get a 0.
- A run that is graded within the 150 s gets its score, also if its clean-up takes longer. It got a 0. A client or gym class of your own may change a grade, so its run still has to end in time.
- Finding the patch in a model's answer takes no longer than the answer is long. For some answers it took minutes, and nothing else was graded on that machine meanwhile.
