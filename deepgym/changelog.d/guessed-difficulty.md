### Changed

- A new gym says `"difficulty": "unmeasured"` in its `metadata.json`. `deepgym new` wrote "easy" into every one, so the word also stood in gyms that an agent had built, though nobody had measured it. A gym that states no difficulty shows up as `unmeasured` in the DeepGym UI and in `deepgym check`, no longer as "medium". Nothing is graded differently, and approvals stay valid. A gym that you registered before shows "medium" until you run `deepgym register` for it again.
- `deepgym check` and the DeepGym UI say that a gym's difficulty is a guess unless `deepgym screen` measured it. For a gym that grades a single answer, that needs an API key. `deepgym screen` ends with the word that fits by its attempts, for you to put in.
- `deepgym harbor export` leaves the difficulty out of `task.toml` if the gym states none, where it wrote "medium".
