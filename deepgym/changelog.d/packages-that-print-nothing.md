### Changed

- **Verifiers that import large packages start faster.** With `pandas` one takes 0.40 s, in 0.8.31 it took 0.51 s. With `scipy.stats` and `sklearn.metrics` it takes 1.06 s instead of 1.32 s.

### Fixed

- **A wrong answer could still get a reward that the verifier did not give, if a verifier script imports a package such as `numpy`, `pydantic`, `requests` or `yaml`.** It concerns only scripts that run the answer in their own way, for example with `subprocess`, and that can end without printing a verdict. DeepGym could not tell whether the package had printed the verdict. Now it knows that these packages print none, and such an answer gets a 0. To find such results of 0.8.31, look in `stderr` for `One in its output counts`. Grade these answers again.
