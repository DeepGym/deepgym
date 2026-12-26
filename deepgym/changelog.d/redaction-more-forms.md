### Fixed

- Credentials are hidden in many more of the forms that a run prints them in: `git diff`, `docker compose` files, a Dockerfile, JSON on one line, `API key: ...` in the output of a program, SQL, the headers and cookies that `curl` sends, and code such as `const apiKey = "..."`. A password of plain words is hidden there beside its name only, so the same word stays readable in a path. Runs recorded before stay as they are. If you shared one that shows a credential, replace the credential.
- Ordinary text stays readable in more places: a placeholder such as `your-api-key-here`, the published default passwords `postgres` and `minioadmin`, and the first word of the line after `scheme: bearer`.
