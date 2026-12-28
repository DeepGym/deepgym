### Fixed

- An exported `multi-turn` gym looks through the work folder (`/app`) before it grades a run. If it can't, the reward is 0. With Python 3.12 or older in the gym's image, as in DeepGym's default one, some such runs ended without a reward instead, and Harbor reported an exception. Export the gym again to get the 0 there too.
