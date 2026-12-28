### Fixed

- In local mode with a Python before 3.12.4, an answer can leave folders that this Python can't delete. That answer got no verdict then, and often no later one did either, in whatever program you started: `unknown_error`, with `maximum recursion depth exceeded` as the `output`. Now it gets its score, and a folder left from before does no harm. Grade such answers again.
