### Fixed

- **Several processes can start on the same new image on E2B in the same moment.** With eight of them, about one start in eight ended in one process with `SandboxError: E2B build requested ...: 400: build is not in waiting state`, while the others got the image. That process waits for the image now, too. It only concerned the first use of an image, by programs that run beside each other: attempts in one process (`max_parallel`) share one build.
