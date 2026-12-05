### Fixed

- verl's `make_verl_reward_fn` now counts its runs without a verdict toward the masked-rate warning (`deepgym.integrations.reward.MaskedRate`), as the other reward functions do. It returned `None` for them, but never logged the warning, so a policy whose failures got masked there went unseen. See `docs/training/reward-contract.md`.
