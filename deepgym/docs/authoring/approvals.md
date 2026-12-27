# Approvals

This page covers `approval.json`: how `deepgym qa --approve` records that an environment
folder passed, what the file holds, and how `deepgym check` tells when the folder has
changed since.

```bash
deepgym qa ./my_gym --mutants --mode docker --approve --by "Jane Doe"
deepgym check ./my_gym
```

`deepgym check` fails once the files no longer match the approval.

## What an approval is

An approval is a record of what was tested: the QA report, the QA rules version that
produced it, and a hash of every file in the folder. `deepgym check` compares the folder
with that record, so it catches accidental edits and edits nobody reviewed.

It is not proof of who approved. `approval.json` is unsigned, and deepgym does not sign it
or verify a signature. Anyone who can edit the folder can rewrite `approval.json` to match
new files, and `deepgym check` then passes. Signing is optional and yours to do: keep the
folder in git and review every change to `approval.json`, or sign the file with your own
tool.

## When it is written

`--approve --by NAME` writes `approval.json` once QA passes with at least one rerun and
every check you asked for (`--mutants`, `--model`) passed. Checks that didn't run are
listed with it, never counted as passed, and `deepgym check` names them. If you approve
without `--mutants`, the mutation check is one of them.

QA runs on a private copy of the folder, so the hashes describe exactly the files it
tested. The folder must be self-contained: no symlinks, and no support files outside it.

## What it holds

- The full QA report, including the QA rules version that produced it. Where a check quotes
  a folder of your computer, such as a grader that prints its own path, the approval has
  `...` in its place, and files of the gym, such as `repo/x.py`, stay. Only the report saved
  under `~/.deepgym/qa/` keeps the paths. That works for the common spellings: a path in
  another place than your gym, written without quotes and with a blank in a folder's name,
  loses only its start. Look at the file before you share it.
- A sha256 and the permission bits of every file in the folder, and the permission bits
  of every directory, hidden ones too, so even a `.DS_Store` Finder adds makes it stale.
  `approval.json` itself and the folder's top-level `.git` are left out.
- The deepgym version and the time.
- The lint warnings from `deepgym check`, under `lint` and marked `"advisory": true`:
  information for the reader, never evidence that the verifier isolates the solution.

It is written once, read-only. Delete it to approve again. It never reaches the agent: a
multi-turn or computer-use session leaves it out of the files the agent starts with.

## Checking an approved folder

`deepgym check` fails when the files no longer match the approval, Harbor task folders
included. It compares the names of all files and folders, the content of each file, and whether
it can be executed. Two differences are no reason to fail, as git does not keep them: who may read
or write a file, and an empty folder that is gone. The check only names what other users could not
read when it was approved, and can read here. If your image copies such a file, set its rights in
the Dockerfile.

An approval is tied to the QA rules version, not to the deepgym version. When the rules
change, older approvals stop counting, even if the file hashes still match: `deepgym check`
fails and names the rules version in the approval and the one your build uses. Delete
`approval.json`, then run QA and approve again. Two builds with the same deepgym version
can have different rules, for example two checkouts of `main`. An approval made under
newer rules than your build knows fails too, and the fix is to upgrade deepgym.

One thing does depend on the deepgym version. Up to 0.8.19, deepgym could leave out a part of a
patch without a word, for example if a hunk's header counted its lines wrong or a blank line stood
before a hunk. If the reference or a control of a gym is a patch that today's reader reads
otherwise, an approval made with 0.8.19 or older no longer counts: `deepgym check` fails and names
the patch and the hunk. Other approvals hold.
