# Build one DeepGym environment

1. Read the supplied source as evidence. Leave it intact. Find a real request and
   a later human action that settled it. If `REQUEST.md` is at the workspace root, it
   holds the request: find what settled that one. In a repository, pair an issue or
   change request with its merged fix and parent revision. In a dataset, pair a dated
   record with its later resolution. For an app, use a recorded workflow and its
   outcome, with the docs in force at the time. If a repository's history holds only the
   fix, or a dataset holds no words of a request, write the request yourself, as somebody
   would who sees the fault and not the fix, and say in `SOURCE.md` that you wrote it. If
   there is no such pair and no such fix, explain what evidence is missing and stop. Apart
   from that request, never invent tasks, records or outcomes.
2. Write the source identifiers, dates, before-state and later answer key in
   `SOURCE.md` at the workspace root. It goes along with the gym, so name no folder of
   this computer in it. Give the solver the request and only the inputs and tools
   available at the time. Keep later records, the reference and hidden checks out of the
   solver's files. Copy data from the source with a command and never type a row of it, and
   if the source holds past decisions, compare your key with every one of them in a script.
3. Run `deepgym new NAME --kind KIND --dir envs`. Choose function, script,
   repo-patch or multi-turn. A multi-turn gym whose solver writes code gets a
   verdict only with `--mode e2b`. With `docker`, `modal` or `local` in your launch
   prompt, ask for code in a function, script or repo-patch gym. With `daytona` or
   `apple`, only a multi-turn gym that writes data files gets a verdict: build one of
   those. If the source allows none of that, stop and ask for a new build with
   `--mode e2b`.
   `deepgym new` writes the files of an example, without its code and controls. Rewrite
   each one for your gym, and add its own code or data and its controls. Keep everything
   the gym needs inside `envs/NAME/`.
   For a repo patch, let it copy the code too: add `--from COMMIT --files PATH ...` with the
   commit before the fix, such as `"FIX^"`, and each file or folder that the changed code needs
   from the repository. A whole package is fine. If you cloned the repository yourself, name the
   clone with `--repo DIR`. The files get into `envs/NAME/repo/` byte for byte, and
   `verifier.py` lists them. If one is missing later, run the same command with its path: it
   only adds files then. Never type a file of the repository out yourself, cut one down or
   write a stand-in for one. Write the id of that commit into `SOURCE.md`: the gate compares
   `repo/` with it, and tells the person which files differ. Nothing of your own belongs in
   `repo/`, least of all a piece of the grader, such as a driver that `verifier.py` starts: put
   it beside `repo/`.
   The gym's code can import what Python brings and the packages that are installed where
   `--mode` runs it. If the code that the answer changes needs another package, or a file of
   the repository that it imports does, find out first whether that package is there: copy the
   code, write the reference, and run QA (step 6) before you write anything else. If QA's
   check `packages_installed` fails, stop.
   Write which package is missing, by the name that installs it, into the first line of
   `envs/NAME/SET_ASIDE.md` and into your last message, so that the person can install it
   there. Never ask for the repository's own project: its installed copy has the fix, so the
   gym would not test the repair. Never write a stand-in for a package. Look for no other fix
   either: in the same repository it would most likely need the package too. If the packages
   are there, name them in `SOURCE.md`, as the gym needs them wherever it runs.
   If the check `reference_hidden` fails, stop in the same way, and write down the path that
   it names: the fix lies where the gym runs, and only the person can change that.
   Use `task.md` for the request. Keep the request's own words, and add what a case
   checks and they leave out: an answer that does all that the task asks for must earn
   full marks. In what you add, say what has to hold, never which line is wrong or why.
   Finding that out is the task. For a repo patch, name the files that it may change,
   then write: "Change no other file and add none." A patch with a new file, such as a
   test, earns 0.
   List verifier support files in `metadata.json`. In a function, script or repo-patch
   gym, name the ones under `repo/` that the solver has to read as `prompt_files` too:
   DeepGym adds their text to the task, so `task.md` needs no copy. In a multi-turn gym,
   leave such a file out of `support_files`: then it lies in the solver's work folder.
   The gate refuses a key that DeepGym does not know.
   The build takes one gym. To give one up, write the reason in the first line of
   `envs/NAME/SET_ASIDE.md` and leave its folder there. The build then checks the
   other gym.
4. Write the historical solution as `reference_solution.py`, a unified diff in
   `reference_solution.diff`, or an episode in `reference_actions.json`. It holds only the
   part of a fix that changes behavior: what only tidies up stays out. In `verifier.py`,
   check the resulting values, files or app state independently. Accept other solutions
   with the same outcome. Let the task say that all else stays as it is, and test that next
   to the change, where a hasty fix breaks what the old code got right. For each check
   in the fix, think of one that is a little too loose, and add an input that only the
   loose one lets through. If the index `01` has to be refused now, `1a` begins like an
   index and must still be refused with the same error, while `0` and `10` must still
   work. If the check is for a class, take an object of another class with the same
   attributes. Then go through the text of `task.md` once more, not the code that it shows.
   Where a sentence speaks in general, such as "all else stays as it is", "whatever the
   folder holds" or "a system folder such as `/tmp`", add a case that is none of its
   examples: `/usr` for that folder. Before you add any case, think of an answer that does
   all that `task.md` says and would still fail it. If there is one, leave the case out, or
   let `task.md` say what has to hold. If only your own control in `must_pass/` fails it,
   check that control first. Run submitted code through the
   scaffold's `deepgym_solution` helper. It brings back numbers, texts, lists, dicts and
   the like. Of any other object `verifier.py` can call the methods, but can't read an
   attribute, so let `task.md` ask for functions and methods that return such values.
   Report a reason for each failed case. If the bug
   is a crash or a hang, report it as that case's error, and grade cases that worked before
   the fix too: only they show QA that the verifier ran the unfixed code. Where every call of
   a broken version may raise, return the error that the code documents as data, so that a
   case still shows what happened. Ask only for names and keys that the code had before the
   fix or that `task.md` says in backticks: a right answer may call a helper something else.
   If a driver of yours calls a new function that the task names, import it inside the
   function that calls it. An import at the top fails in every case with the unfixed code.
   If the source is in a Git repository, GitHub included, a function or script gym
   also needs `controls/must_fail/before_fix.py`: the code as it was before the fix,
   copied, with the names the reference uses. It has to run by itself: copy into it what
   it imports from its own package, or cut it to what the reference has. It must earn
   zero. If it earns more, correct `verifier.py`, not this file. If there is no such code,
   because the fix only added something, nothing worked before it or the source is data,
   write only a comment there that says so. Never make up an old version. A repo patch
   needs no such file.
5. Put a plausible shortcut in `controls/must_zero/` in the reference's format.
   For example, return the same answer on every input. Choose a shortcut that
   changes a measured outcome from the starting state. Record the actual outputs
   or case results so QA can verify the change. Every run must return a verdict
   with zero reward and no `error_type`. Use a first line of `# expect: TEXT` to check the specific
   failure reason when possible. Put a right answer that is written another way than the
   reference in `controls/must_pass/`: it must earn 1. If `task.md` says what a part of the
   answer is worth, put an answer that lacks this part in `controls/must_score/`, with the
   score that it must get in front of its name, as in `0.6_no_unit.py`. Work that score out
   from `task.md` before you write the file, and never take it from a run of the verifier.
   If it was wrong by `task.md` and no command of yours may rename or delete the file, write
   another answer into it, one that is worth the score in its name.
6. Run `deepgym qa envs/NAME --mode MODE`, using the mode in your launch prompt.
   If this command is stopped before it is done, the check goes on. Run the same command
   again for its report: you get it if the gym and `SOURCE.md` are as they were when the
   check began.
   For Python functions, scripts and native repo patches, add `--mutants`.
   Each mutation should lose full credit. Add it for a task whose answer is data
   too: a JSON answer, or a multi-turn episode that writes a report. There, make
   the reference `write_file` actions and nothing else, name each answer file
   `.json`, `.csv`, `.tsv`, `.txt` or `.md`, and keep in it only what the verifier
   grades. QA changes one value at a time, a number or a string, and each wrong
   version must lose full credit too.
   For repo patches, execute the fixed
   code and report its graded cases or observed test-driver exit on every
   reference replay. Include the pre-fix files in
   `support_files`. The builder independently grades two valid diffs: one leaves
   the pre-fix files unchanged and one adds a comment or blank line to a file
   the reference fixes. For a Python function or script it generates a
   stub with fixed script output, and for a multi-turn task it replays an agent
   that stays busy without solving the task. The builder installs its regression controls
   under `controls/must_fail/` before QA. Leave the names `deepgym_baseline` and
   `deepgym_unrelated_edit` to the builder. Each replay must earn zero, including
   these probes that intentionally leave the task unsolved.
   Partial reference hunks are checked separately and must score below full marks.
   Compatible packaged wrong answers run as zero-reward controls too. Reserve the
   `deepgym_hunk_` and `deepgym_scaffold_` prefixes for these controls. A full score
   requires every reported case to pass.
   Read the checks. Fix the gym and rerun until the reference earns 1 on every
   run and the empty answer and shortcut each earn 0 with a verdict. The file that QA
   names at the end lists the cases that each answer failed, and why: see there that each
   control fails for the reason you meant. To try one answer alone, which is much faster, run
   `deepgym run envs/NAME --solution FILE`. Keep
   failures and unavailable checks visible.
   Once QA passes, end `SOURCE.md` with the heading `## Check before you approve`. The build
   shows the person who approves the gym what stands under it. Write one short `- ` line for
   each thing that they have to decide or know: that you wrote the request yourself, what you
   decided where it leaves something open, what you ask for beyond its words, and what no case
   checks, with the reason. Leave out what QA says itself. If there is nothing, write
   `- Nothing.` These lines need no new check. Report completion only after QA
   passes. If blocked, leave the workspace and explain why. Never create
   `approval.json` or run `qa --approve`. A reviewer owns approval. Passing
   these controls checks the verifier. Task difficulty needs separate evidence: leave
   `difficulty` in `metadata.json` at `unmeasured`.
