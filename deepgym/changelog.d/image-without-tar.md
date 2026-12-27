### Fixed

- A Harbor task on an image without `tar` or `gzip`, such as `amazonlinux:2023`, ends without a score and says to install them. Each answer got 0 there, a right one too, wherever DeepGym packs the work directory for the grader: in Docker, Modal, Daytona and Apple containers. If you graded on such an image, install both and grade again.
