### Fixed

- **A step that Ctrl-C cuts off has no reward.** In 0.8.26, a local session or one in Docker could note 0.0 for the step at work, and a trace of `deepgym screen` kept that. If a trace of 0.8.26 has no final result, don't use its step rewards. The same went for a program of your own that ended while a daemon thread of it scored a local session: that thread got a score of 0, and now it gets an error.
