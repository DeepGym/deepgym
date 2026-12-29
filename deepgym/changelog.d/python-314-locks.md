### Fixed

- On Python 3.14, a verifier that runs the answer in several threads and also sets an alarm of its own could stand still until its time limit, so a right answer scored 0. [A fault in Python 3.14](https://github.com/python/cpython/issues/148874) kept a lock closed for good if the alarm went off just as a thread got it. DeepGym opens it again now. Grade the answers of such a verifier again that ran out of time.
