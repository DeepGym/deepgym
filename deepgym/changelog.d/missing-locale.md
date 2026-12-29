### Fixed

- **No session and no Harbor task could run if the image's `LC_ALL` names a locale that the image doesn't have and its `/bin/sh` is bash,** as in Fedora with `LC_ALL=en_US.UTF-8`. Each run ended with an error, lately `Refusing the sandbox`, and none with a score. That was so in every version until now, except on E2B.
