### Added

- The verl agent loop takes `reward: passed`: an episode earns 1.0 only when the final verifier passes, so partial credit earns nothing. `reward_extra_info.score` keeps the verifier's own score.
