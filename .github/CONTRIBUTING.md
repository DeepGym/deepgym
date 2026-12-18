# Contributing to DeepGym

Thanks for helping. New environments, verifiers, benchmark importers, integrations
and docs are all welcome.

## Hacktoberfest

DeepGym takes part in Hacktoberfest. Pick an issue labelled
[`hacktoberfest`](https://github.com/DeepGym/deepgym/issues?q=is%3Aissue+is%3Aopen+label%3Ahacktoberfest)
or [`good first issue`](https://github.com/DeepGym/deepgym/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22),
comment that you're taking it, and open a PR. Merged PRs get `hacktoberfest-accepted`.
PRs that only reformat code, fix one typo, or are AI-generated without being run
are closed as spam.

## Setup

```bash
git clone https://github.com/DeepGym/deepgym.git
cd deepgym/deepgym          # the Python package lives in deepgym/
pip install -e ".[dev]"
pytest                      # no Daytona or API keys needed
ruff check src/ tests/ && ruff format --check src/ tests/
```

The live sandbox tests run only on a provider you name, for example
`DEEPGYM_LIVE_PROVIDERS=docker pytest tests/test_sandboxes_live.py`. `docker` and `apple`
start containers on your machine. `modal`, `e2b` and `daytona` cost money. The agent live
tests have their own switches, see `deepgym/docs/agent-harnesses.md`.

The DeepGym UI lives in `deepgym/console-ui/` (Next.js static export, built with bun).
`pip install deepgym` already includes the built UI. From a clone, install bun first (a
separate tool that pip does not install), then build the UI once with
`cd console-ui && bun install && bun run build`.

## Add an environment

The fastest way to contribute. Each built-in environment is a folder in
`src/deepgym/envs/<name>/`:

- `task.md`: the prompt the model sees.
- `verifier.py`: scores a solution. Use `load_solution` / `run_solution` from
  `deepgym_solution` so the solution runs isolated from the judge; never import
  or exec it yourself. `deepgym new NAME --kind function` writes a working one.
- `reference_solution.py`: a correct solution. It must score 1.0.
- `metadata.json`: id, name, difficulty, domain, tags.

Then add an entry to `src/deepgym/envs/registry.json`. `tests/test_envs_smoke.py`
runs every registered environment against its reference solution, so `pytest`
tells you if it works. Also check that an obviously wrong solution scores below 1.0.

## Code style

- Python 3.10+, type hints on public functions, docstrings on public classes and methods.
- Ruff for linting and formatting, single quotes.
- Tests for new behaviour, in `tests/`.

## Releases

Releases are tag-driven. Between releases `main` carries a development version such as
`0.7.0.dev0`, so a checkout of `main` never reports the version of a release. To release,
set `version` in `pyproject.toml` and `__version__` in `src/deepgym/__init__.py` to the
release number, and run `python scripts/fold_changelog.py X.Y.Z` from `deepgym/`: it
writes the changelog fragments into `CHANGELOG.md` as the `## X.Y.Z (date)` section and
deletes them. Merge that, then push a `v*` tag (`git tag vX.Y.Z && git push origin vX.Y.Z`).
After the release, set both to the next development version. Branch pushes and PRs run CI
only; a tag also publishes to PyPI, and fails if the tag isn't the built version, that
version is already on PyPI, `CHANGELOG.md` has no section for it, or a fragment is left in
`changelog.d/`.

## Submitting changes

1. Fork the repo and create a branch (`feat/...`, `fix/...`, `docs/...`).
2. Make the change with tests.
3. Add a changelog fragment, a new file `deepgym/changelog.d/<short-name>.md`, instead of
   editing `CHANGELOG.md`, so open PRs don't conflict over it. It holds one or more
   `### Added`, `### Changed` or `### Fixed` headings, each with its bullets:

   ```markdown
   ### Fixed

   - `deepgym run` exits 2 when the run got no verdict.
   ```

4. Run `pytest` and `ruff`.
5. Open a PR that says what changed and how you tested it. Its title becomes the commit on
   `main`, with no description, so write it as `type(scope): what changed` in plain words,
   short enough that it fits in 60 characters with the ` (#N)` added at merge.

Before we can merge your first PR, you'll need to sign our
[Contributor Assignment Agreement](CLA.md). A bot comments on your PR with a link.
Signing takes a minute and covers all your PRs.
