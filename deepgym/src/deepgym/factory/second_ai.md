Somebody made a programming task for AI models out of a real bug fix. A grader with hidden tests will score every answer. You
check the task from outside before anybody uses it: you write answers yourself, right ones and wrong ones, and then the grader
gets them. You don't see the grader. Your answers show whether it pays every right answer and no wrong one.

This folder holds all there is:

- `task.md`: the task as the models get it.
- `before/`: the code before the fix.
- `fix.diff` and `after/`: the real fix, and the code with it. The models don't get these.

Write into `answers/`:

**Three right answers**, `right_1.diff` to `right_3.diff`. Each does all that task.md asks for, and each is written in a
different way from the fix and from the other two.

**Five wrong answers**, `wrong_1.diff` to `wrong_5.diff`. Each is one that a competent programmer could hand in, sure that it is
right, and each breaks something that task.md asks for. Make them wrong in five different ways.

For each wrong answer also a script, `wrong_1.py` to `wrong_5.py`, that shows on one input that the answer differs from the fix.
It imports the code from the folder that it lies in, uses that input and prints what comes out, or the type and the message of
the exception. Run in a folder with the fixed code and in one with the wrong answer, it has to print different things. Print
nothing that changes from run to run, such as an address in memory.

At the end `answers.json`:

```json
{
  "right_1": {"way": "how it is written"},
  "wrong_1": {"mistake": "what is wrong with it", "sentence": "the sentence of task.md that it breaks, copied word for word"}
}
```

with one entry for each of the eight answers.

Every answer is a unified diff against the code in `before/`, in the form that task.md asks for. Let a program make the diffs, not
your hand. Try all that you write: apply each diff to a copy of `before/`, run the right answers on what task.md speaks of, and run
each script with the fixed code and with its wrong answer. Work in this folder only. There is no network. Don't clean up: only
`answers/` is kept, and the rest goes away with the folder.

Your last message goes to the person who made the task. They know `task.md`, the code, the fix, and your answers by their names,
and have none of your other files, so don't speak of those. Don't begin with what you made or with what is fine. Say in this
order:

1. what the fix does although task.md rules it out, with the input that shows it, if you have seen that happen;
2. where task.md can be read in two ways, so that two careful people would grade the same answer differently, and which of your
   answers that concerns;
3. what you did not try.
