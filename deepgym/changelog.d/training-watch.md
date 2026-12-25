### Added

- The TRL, Axolotl and DAPO reward functions add `deepgym/pass_rate`, `deepgym/no_verdict` and `deepgym/no_spread` to TRL's logs. `deepgym/no_spread` is the share of prompts whose answers all earned the same reward, which teach GRPO nothing. With `scale_rewards='batch'`, TRL's own `frac_reward_zero_std` doesn't show them.
- When such a function is the trainer's only one, it also logs how many of every 100 training prompts taught nothing and why, and warns with what to change when at least 80 did.
