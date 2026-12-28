### Changed

- When a trainer warns that many samples got no verdict, the line now says why. After `75 of the last 100 samples got no verdict and were kept out of training`, it gives the most frequent error, how many samples it cost, and how many other errors there were. It holds for TRL, Axolotl, DAPO, verl and OpenRLHF, and for `RewardFunction` and `RubricReward`.
