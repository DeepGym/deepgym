### Fixed

- A Claude Code build from a file on `raw.githubusercontent.com` may read `github.com` pages with WebFetch, such as the repository's issues, pull requests and commits, to find the request a gym is built from and its fix. Its shell still reaches only the source host. The build prompt names those pages for a source in a GitHub repository.
