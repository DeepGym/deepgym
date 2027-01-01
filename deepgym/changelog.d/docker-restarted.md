### Fixed

- **If Docker is restarted while answers are graded in its containers, the ones at work have no verdict.** Until now most of them got a 0, right answers too. An update of Docker restarts it, for example. If the `output` of a result with a 0 says `Container deepgym-... stopped` and Docker was restarted at that time, grade the answer again.
