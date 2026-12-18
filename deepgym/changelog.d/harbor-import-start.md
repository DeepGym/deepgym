### Changed

- An E2B build that can't prepare a Harbor task image now ends with `IncompatibleTaskError` and the reason before any sandbox starts: no package manager to add a missing tool, a tool still missing after the install, or a program root runs that can't safely be given to root. Template names include these build steps, so each task image is built once more.

### Fixed

- A Harbor task whose image is on public ECR (`public.ecr.aws`) now starts as its image says, as on Docker Hub and GHCR: DeepGym reads the image's digest, user and working directory from the registry. Before, the task needed the image pinned with `@sha256` and its user and `workdir` set by hand.
- On E2B, a Harbor task image that lacks what sessions run as root (bash, python3, util-linux, useradd, nologin or GNU coreutils), such as an Alpine image, now gets it at build with apt-get, apk, dnf or yum, and nologin is linked to `/usr/sbin/nologin` where the image has it elsewhere. The CLI template installs Node with any of them too, where it used only apt-get and failed with exit code 127.
- On E2B, a program root runs from the system `PATH` that another account owns or can change, such as one an installer left owned by its archive's uid, is now made root's alone when the image is built. Before, the session refused to start. What root doesn't own is given to root without setuid or setgid, and group and other write access is removed, also for a program in another account's home when root owns the home folder and only root can write to it. The build is still refused where it would have to change a shared folder such as `/tmp`, anything other than a file or folder, or the home folder of an account other than root.
