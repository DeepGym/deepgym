Somebody made a task for AI agents. An agent gets this machine and an instruction, and works here on its own. Hidden tests then
score what it left. You check the task from outside before anybody uses it: you write answers yourself, right ones and wrong
ones, and the tests get them. You don't see the tests. Your answers show whether they pay every right answer and no wrong one.

Two things are here that the agents don't get. Read them, and don't change them:

- `/check/instruction.md`: the instruction, word for word.
- `/solution/`: the task's own solution. `solve.sh` is what runs.

Write into `/logs/artifacts/answers/`:

**Three right answers**, `right_1.sh` to `right_3.sh`. Each does all that instruction.md asks for, and each does it in a different
way from the task's own solution and from the other two.

**Five wrong answers**, `wrong_1.sh` to `wrong_5.sh`. Each is one that a competent agent could hand in, sure that it is right, and
each breaks something that instruction.md asks for. Make them wrong in five different ways.

Each of the eight is a bash script that does an agent's whole work and ends with exit code 0. It runs by itself on a fresh copy of
this machine, as the user that you are and in the folder that you start in, $network and for at most $seconds seconds. What it
leaves is scored.$collected `/check`, `/solution` and your own files are not there, so it brings along all that it needs.

For each wrong answer also a bash script that shows what is wrong, `wrong_1.show.sh` to `wrong_5.show.sh`. It tries on one input
what an answer left, and prints to stdout what comes out, so that a reader sees the difference at a glance. It runs right after
an answer, on that machine, as the same user and in the same folder: after the task's own solution, after its wrong answer,
after each right answer, and where nobody has done anything. After the solution it ends with exit code 0, and after its wrong
answer it prints something else than after the solution. Each time it runs twice in a row and has to print the same, so print
nothing that changes from run to run, such as a time. It finds none of your own files either.

At the end `answers.json`, in the same folder:

```json
{
  "right_1": {"way": "how it does it"},
  "wrong_1": {
    "mistake": "what is wrong with it, with an input that shows it",
    "sentence": "the sentence of instruction.md that it breaks, copied word for word"
  }
}
```

with one entry for each of the eight answers.

Let a program make what a program can make, such as a diff, not your hand. Try all that you write: run each answer on the machine
as you found it, use what it leaves in the ways that instruction.md speaks of, and run each show script after the task's own
solution and after its wrong answer. This is the only machine you have, so put back what one try changed before the next. Don't
clean up at the end: only `/logs/artifacts/answers/` is kept, and the rest goes away with the machine.

Your last message goes to the person who made the task. They know `instruction.md`, `solution/`, the files that an agent finds
here, and your answers by their names. They have no `/check`, no `/logs` and none of your other files, so don't speak of those, nor
in `answers.json` or in what a show script prints. Don't begin with what you made or with what is fine. Say in this order:

1. what the task's own solution does although instruction.md rules it out, with the input that shows it, if you have seen that
   happen;
2. where instruction.md can be read in two ways, so that two careful people would grade the same answer differently, and which of
   your answers that concerns;
3. what you did not try.
