### Added

- **The agent of a build or a repair can try one answer** with `deepgym run envs/NAME --solution FILE`, before it asks for every check. It sees what that command shows outside a build. The answer runs where the build's checks run, after any check or answer that is still running, and it does not count as a check of the gym.
