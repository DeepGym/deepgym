### Changed

- **An answer that raises an error or ends its process now gets a 0 in a process pool of the verifier too.** Until now such a run had no verdict, so training left it out. This holds for a `multiprocessing` pool and for a `ProcessPoolExecutor`, if the verifier doesn't handle the error. An answer that is too slow still has no verdict there, as the machine may be why. If it has to score 0 in your gym, call it in the verifier's own process. Export a gym to Harbor again to have this there too.
