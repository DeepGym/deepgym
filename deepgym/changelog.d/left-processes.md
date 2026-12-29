### Fixed

- **In local mode a right answer could score 0 if the verifier left a process running.** A `ProcessPoolExecutor` that isn't shut down does that, and so does `joblib` with `n_jobs=2`, and with it scikit-learn's `cross_val_score` and `GridSearchCV`. DeepGym waited for that process too, until the run's time was over. That was so in every version tried, back to 0.6.0, and `AsyncDeepGym` did the same. In a local session it happened with a program that the verifier itself had started, such as a server. Now the verdict counts once the verifier has ended. Grade those answers again whose `error_type` is `solution_timeout`. In Docker they scored right.
- What such a verifier left running is asked to end once its verdict is there. In a local session it goes on until the session closes, as before.
- **A local session could hang for good** when its verifier or a command reached the time limit, if one of these had started a process in a session of its own that kept the output open.
- `DeepGym.run` no longer raises a `UnicodeDecodeError` in local mode if the verifier prints something that isn't UTF-8.
