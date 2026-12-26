### Changed

- On a Linux machine where no local sandbox works, DeepGym says why: `bwrap` is not installed, or it is installed and AppArmor stops it, as on Ubuntu 24.04. It names the way out for each, the command to install it included. Before, it said to install `bubblewrap` in both cases.
