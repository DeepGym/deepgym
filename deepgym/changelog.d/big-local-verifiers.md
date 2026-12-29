### Fixed

- **Do you grade sessions in local mode with a verifier of more than about 80 KB?** On Linux such a
  verifier could not start (`Argument list too long`), and on a Mac one of more than about 750 KB.
  So verl's session tool gave every answer 0, and `run_episode` stopped with that error, or gave 0
  if it was the step verifier that was too big. That was so since 0.5.0. Now the verifier's size
  makes no difference. Train a model again that learned from such zeros. For saved runs,
  `grep -rl 'Argument list too long' ~/.deepgym/traces` lists those to grade again.
