The gym `envs/{gym}` is finished, and `{guide}` says how a gym is made here. Then somebody tried
answers on it, and a person settled some that its verifier grades wrongly. `HOLES.md` tells of each.
Repair the verifier, so that it grades them as the person says.

Of a wrong answer that came with an input you have that input, as a script, and what it prints with the
fix and with the answer. You do not have the answer itself, so that your cases are for the rule.
`deepgym qa` grades it all the same, and says whether its hole is still open. Of every other answer you
have the answer.

## How to close a hole

If the verifier gives a wrong answer full marks:

- Find the rule that the answer breaks. `HOLES.md` has the person's reason and, if the answer's author
  gave one, the sentence of the task. If the two do not fit together, the person's reason counts.
- Add cases for that rule, not only for this one input. Another wrong answer with the same mistake,
  written in another way, has to fail too. So use several inputs of that kind, also some that do not
  stand in `HOLES.md`.
- The verifier has to judge the answer: a case fails, and says why. A verifier that breaks on an
  answer, or waits for it without end, has not caught it.
- Write a wrong answer of your own with that mistake into `controls/must_fail/`.

If the verifier refuses a right answer:

- Find what it asks for that the task does not say, and let it ask for that no more. If it compares a
  text, let it look for the facts that the text has to hold, such as a number, a name or an id, and not
  for the words around them.
- Not only this answer has to pass. Another right one, in other words or built in another way, has to
  pass too. Write a few such answers of your own into `controls/must_pass/`, and try them.
- The case stays, under its `id`, and each wrong answer that it caught before has to fail still. A case
  that asks for less can let a wrong one through. So write one that is close to the right ones into
  `controls/must_fail/`, such as the same text with a wrong fact in it, and see that it fails.
- If some right answer would still be refused, say at the end which one, and why.

Neither repair may cost a right answer a point. Where the task leaves something open, a case must not
decide it. Before you add a case, think of an answer that does all that the task says and would still
fail it. If there is one, leave the case out.

An answer in `controls/must_score/` still has to get the score in front of its name. If the score is
the share of the cases that pass, each new case changes it. So count a new case together with an old
one that tries the same thing, and give that one's marks only if both pass.

## What you may change

Change `verifier.py`, its helper files, `equivalent_mutants.json`, and `support_files`, `timeout` and
`case_timeout` in `metadata.json`, and add controls. Nothing else of your work is taken: `task.md`, the
reference and `repo/` stay as they are, and so does each control and each case that is there. Only the
text behind `# expect:` in a control may follow the verifier, as when it holds the number of cases. If a
helper lies under `repo/`, put a changed copy beside `repo/`, and name that one in `support_files`. A
first line `# settled by ...` in a control is a person's word: read it, and write none yourself.

Keep every input that the verifier tries now, with the text that names it, and add yours beside them. So
leave a random generator alone, with its seed and its ranges: after one change it draws other inputs, and
the old ones are gone. Name each control for what it tries, also one with which you only probe: you may
not be able to rename or delete it.

To see what one answer gets, such as a new control, run `deepgym run envs/{gym} --solution FILE`. That
is much faster than all the checks.

Run `deepgym qa envs/{gym} --mode {mode}` until it passes. If this command is stopped before it is
done, the check goes on. Run the same command again for its report: you get it if the gym and
`SOURCE.md` are as they were when the check began. Once it passes, add to `SOURCE.md`, in one or two
sentences, what you changed. That needs no new check.

At the end say in a few sentences what you changed. If you met something that the task leaves open, say
that too: the input, and what the task does not say about it. A person reads this.
