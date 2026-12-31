# Traces

This page covers recording graded agent episodes as traces with `dg.trace()`, what a
trace holds, where traces are kept on disk, grading saved answers again, and exporting
traces as training data in JSONL, Parquet (verl and TRL rows) or ATIF. Comparing two
runs task by task, scanning traces for what the verifier didn't catch and building
versioned datasets from traces have their own pages: [Compare two runs](compare.md),
[Scan traces](scanners.md) and [Datasets](datasets.md).

## Record an episode

An episode is one agent working through a multi-turn task in a sandbox.
`dg.trace()` records a multi-turn episode while it runs, as training data. It works like
[`dg.session()`](environments/sessions.md), and each step also takes the model messages
behind the action:

```python
from deepgym import load_environment
from deepgym.traces import AgentMeta

agent = AgentMeta(name='react-shell', model='Qwen/Qwen3-8B', sampling={'temperature': 0.7})
env = load_environment('todo_list', variant=3)
with dg.trace(env, agent, variant=3) as tr:   # variant here only labels the provenance
    obs = tr.start()
    while not tr.done:
        action, messages = my_agent(obs)   # messages: this turn's new TraceMessages
        obs = tr.step(action, messages).observation
    tr.score()
print(tr.trace.has_verdict)
```

- `TraceMessage(role=..., content=..., token_ids=..., logprobs=..., weight_version=...)`
  holds one model message; token ids, logprobs and the weight version are optional.
- When you run the sampler yourself, record what it produced on each assistant message:
  its token ids, the logprob of each token, and `weight_version`, your name for the
  weights that wrote it (a checkpoint, a training step). A trainer that compares its own
  logprobs with the sampler's needs the sampler's tokens, and tokenizing the text again
  does not always give the same ones. When weights are swapped while an episode runs, its
  messages name different versions. When they are swapped in the middle of one reply, name
  the version that wrote its first token: versions per token are not recorded.
- When one model reply issues several actions, step each one and pass the reply's
  messages with the first only; the others belong to the same turn (`trace.turns`).
- `tr.step(action, messages, usage=Usage(...), cost_usd=...)` also records the provider
  token usage of the model calls since the previous step (`deepgym.traces.Usage`: input,
  output, cache-read, cache-write and reasoning tokens, reasoning being part of output)
  and, if you price it, what it cost in USD. Like messages, pass a reply's usage with its
  first action only, so totals count it once. Under `dg.trace()` the agents in
  `deepgym.agents` do this for you. Their costs come from the `TokenPrices` you give them,
  or, for a CLI run, the CLI's own reported total (Claude Code's `total_cost_usd`, which
  takes precedence over `TokenPrices`); without either, the cost is null, never a guess.
- A traced episode refuses actions after `score()`, so its verdict always matches the
  state it ends in.
- `variant`, `seed` and `reference` (the reference solution's source) only go into the
  provenance; load the environment with the same variant yourself.

The agents in `deepgym.agents` take the traced session in place of a session. Here Claude
Code works on a task inside the sandbox:

```python
from deepgym import DeepGym
from deepgym.agents import Budget, ClaudeCodeAgent
from deepgym.traces import AgentMeta

dg = DeepGym(mode='daytona')
# allow_model_credentials: the CLI, and so the model, can read the provider API key
agent = ClaudeCodeAgent(model='claude-opus-5-5', allow_model_credentials=True)

# env: a MultiTurnEnvironment whose image has the Claude Code CLI, with 'cli' in
# allowed_actions and cli_provider_egress=True (see the examples)
with dg.trace(env, AgentMeta(name='claude-code', model='claude-opus-5-5')) as tr:
    agent.run(tr, tr.start(), task=env.task, budget=Budget())  # no turn, time or USD limit
    tr.score()

print(tr.trace.has_verdict, tr.trace.usage, tr.trace.cost_usd)
```

The environment is the one in
[the examples](examples.md#run-claude-code-or-codex-in-the-sandbox), and
[agents](agent-harnesses.md) covers the other agents and the CLI's isolation. What lands
in the trace depends on the agent:

| Agent | Records |
|---|---|
| API tool agents | Each step's model messages, token usage and cost, and the messages no step followed |
| Computer-use agents | The same, with no screenshot in the messages: each is a step's observation |
| Claude Code, Codex | One step holding the CLI's own events (tool calls, edits, output), and the run's token usage and cost when it ends; no model messages |
| Your own loop | What you pass to `tr.step(action, messages, usage=..., cost_usd=...)` |

## What a trace holds

- **Provenance:** environment name, variant and seed; SHA-256 hashes of the environment
  definition, task, verifiers and reference; the image the sandbox booted with the digest
  its provider resolved, or why there is none (`digest_unavailable`); the deepgym version
  and the git commit of the deepgym checkout (null for an installed package), with whether
  it had local changes; the provider; and the agent, model and sampling config you pass.
- **Every step:** the action, the model messages behind it with optional token ids,
  logprobs and weight version, the provider token usage and USD cost of the model calls
  behind it, what came back, the step reward with the step verifier's output, exit code
  and error.
- **Usage outside any step:** a model call that led to no action (a closing answer, a
  refusal, a reply cut off, or one after which a budget ran out) is on no step, and nor is
  a CLI agent's run, whose one step is recorded before the CLI reports its usage. Their
  usage and cost are in `trace.unattached_usage` and `trace.unattached_cost_usd`.
  `tr.record_unattached_usage(usage, cost_usd)` records it; the agents do when they finish,
  including when an error ends the run.
- **Messages outside any step:** the model messages of such a call are in
  `trace.unattached_messages`, in order, with what was sent since the last action (its
  result, a reminder). So a closing answer, a refusal, a reply cut off and a response the
  provider failed are all in the trace, and the steps' messages followed by these are the
  whole conversation. `tr.record_unattached_messages(messages)` records them; the API tool
  agents do when they finish, including when an error ends the run. Record them after the
  last step. Scanners and review queue items read the steps' messages only, so they do
  not see these yet.
- **Incomplete usage:** `trace.usage_complete` is true when no model call was flagged
  incomplete. It is false when some call reported no usage, or only part of it (a failed
  request, a response cut off, an error that ended the run mid-call, an interrupted CLI
  run). Unknown usage is never counted as 0 tokens: the token totals then count only what
  was reported, a lower bound, and the cost total is null. `tr.mark_usage_incomplete()`
  flags it.
- **Usage totals:** `trace.usage` and `trace.cost_usd` sum the steps and the unattached
  usage, and are null when nothing reported usage, so unknown never reads as 0; the cost
  is also null when any part of the usage has no cost. For the agents in
  `deepgym.agents` they match `AgentResult.usage` and `AgentResult.cost` up to float
  rounding (the trace sums costs exactly, the agent adds them one by one), with two
  exceptions. When nothing reported usage, `AgentResult.usage` has zero tokens while the
  trace's totals are null; `AgentResult.cost` is $0 only if no call was made (a run whose
  only request failed has a null cost in both). And an incomplete CLI run keeps its
  partial CLI cost in `AgentResult.cost`, labelled incomplete, while the trace's cost
  total is null.
- **What ended the episode early:** `trace.error`, the `end` event's `error`, is the error
  of a step that failed and so ended the episode (a sandbox the provider lost, say, with
  the provider's own text), of a `start()`, `finalize_cli()` or `score()` that failed, or
  of the code in the `with` block that raised. Without one of those it is what an agent run by
  `play_episode` says of its own end, such as the provider's words for a request that it
  refused. `tr.record_error(error)` records that. It is null when nothing ended the episode
  early; a rejected action does not.
- **Every result of `score()`:** the last is the verdict, with `has_verdict`, and earlier
  ones stay in `prior_results`. A trace holds their texts redacted (see
  [Credentials in traces](#credentials-in-traces)); scores are kept as graded.
- **The final reply:** `trace.final_reply` is the agent's
  [final reply](environments/sessions.md#grading-the-agents-reply) as the final verifier
  was given it at the last `score()`, so a task graded on the reply can be graded again
  from its trace. It is the whole text, never cut, with tool credentials redacted as in
  tool results. A trace also holds values that look like credentials redacted (see
  [Credentials in traces](#credentials-in-traces)): the verifier reads them, so a reply
  that held one cannot be graded again from the trace. A Claude Code or Codex run records
  its reply redacted against all the run printed, further than the verifier's copy (see
  `Session.reply`'s `recorded`). It is recorded before the grade, so a grade that fails
  still leaves it. It is empty when the agent gave no reply, and null when none was
  recorded: an episode never scored, or a single-turn attempt.
- **The models that answered:** `provenance.agent.served_models` has the model ids the
  replies named, each once: an API agent's responses, or a CLI agent's output. A CLI
  agent's reply from another model than the one requested ends the episode, with no
  verdict (`error_type` `model_mismatch`) only before any model output (any reasoning,
  message or action) on the agent's first action. Any other is scored; see
  [Which model answered](agent-harnesses.md#which-model-answered).
- **The files a desktop episode changed:** a computer-use agent saves its work through
  the applications on the desktop, so no action names the file. `trace.files_changed`
  lists the regular files under the agent's home and the work directory that were
  created, changed (another size or modification time) or deleted between the end of
  setup and the first `score()`, sorted by path. Each entry has the `path`, the `change`
  (`created`, `changed` or `deleted`) and `size_bytes` (null for a deleted file). No
  file contents are recorded, links are not followed, and everything that changed there
  is listed, so the applications' own settings and cache files can be in it too. It is
  recorded for desktop episodes only. It is empty when nothing changed, and null when
  the files were not compared: not a desktop episode, never scored, or the files could
  not be listed. In that last case `trace.files_unlisted` has the error, which never
  fails the episode or changes its grade. Whole-trace exports carry both fields (a JSONL
  row, the `trace` column of a Parquet row, ATIF's `extra.deepgym`); `--rows rl` rows do
  not.

Traces use a versioned, frozen schema (`deepgym.traces.Trace`, schema 1.7); schema 1.0
to 1.6 traces still load and export, without the files a desktop episode changed, 1.0 to
1.5 traces also without weight versions, 1.0 to 1.4 traces also without the models that
answered, 1.0 to 1.3 traces also without messages outside steps, 1.0 to 1.2 traces also
without the final reply, and 1.0 and 1.1 traces also without usage. A deepgym release from
before a schema version does not read its traces. Docker and Apple container report the
image digest from the container, and Daytona from its snapshot; images Daytona builds,
Modal, E2B and the local backend give a `digest_unavailable` reason instead.

## Credentials in traces

A trace file is redacted in one place, as each event is written (by `dg.trace()` and by
`write_trace`), with the redaction the CLI agents use (`deepgym.redaction`): every value
that looks like a credential becomes `[REDACTED]` in every key and every string of the
event, for every agent, except a step's action, which is written as the agent sent it,
and the trace schema's own. Those are the field names of its models, values it types as a
literal, an enum, a number or a time (a role, an action type), and what the framework
itself sets: an event's name, schema version and trace id, the provenance's hashes, the
agent's name and model, and a grade's sandbox id. Everything else is redacted, a case's
id and a weight version included. A free-form field (a verifier's `metrics`, a step
verifier's output, observation `metadata`, sampling settings) is data: its keys are
redacted as well as its strings.

This finds many credentials and not all: **What stays readable** below names the usual
cases. So read a trace before you pass it on, or keep secrets out of the sandbox.

- **Observation metadata:** the keys the session writes (`exit_code`, and for a CLI step
  `stop_reason`, `cli_version`, `reasoning_effort`, `version_source`, `version_error`
  and `web_search`) are the schema's own, so `TraceStep.exit_code` always reads its step.
  `exit_code` and `web_search` are a number and a flag. `stop_reason`, `reasoning_effort`
  and `version_source` are kept only when DeepGym defines the value (a termination reason,
  a reasoning level, the version check) or it is empty, as an `error_type` is, and are
  replaced whole by `[REDACTED]` otherwise; the session also drops an effort the sandbox's
  supervisor reports that is not one of those. The CLI's version and version error, which
  the sandbox printed, are text. Any other metadata key is data.

- **Verdicts:** a grade's `error_type` decides whether it has a verdict, so it is kept
  when it is an error type DeepGym defines (the model-fault ones and those with no
  verdict) or empty, which holds nothing, and replaced whole by `[REDACTED]` otherwise: the
  verdict a trace reads back is always the one graded.
- **Every event validates:** a string that redaction would leave breaking its field's
  constraint (a pattern or a length) is written as a placeholder that meets it.
- **What is found:** a value of at least 8 characters, written whole in one text, read
  after its JSON escapes:
  - A token of a known kind, by its form alone, such as `ghp_...` or `sk_test_...`: of
    OpenAI, Anthropic, Groq, xAI, Perplexity, Replicate, NVIDIA, LangSmith, ElevenLabs and
    Hugging Face; of GitHub, GitLab, npm, PyPI, RubyGems and Docker; of AWS, Google, Azure,
    Alibaba, Cloudflare, DigitalOcean, Heroku, Fly, Databricks, Supabase, PlanetScale,
    Vault, Terraform, Pulumi, Doppler, OpenShift, Tailscale, 1Password, age, E2B, Daytona
    and Modal; of Stripe, Shopify, Square, Slack, Telegram, Discord, SendGrid, Mailchimp,
    Brevo, Notion, Linear, Airtable, Figma, Postman, Atlassian, Grafana and Sentry; and a
    JWT. The forms are in `deepgym/known_tokens.py`. Some of these services have older tokens
    without such a form.
  - An AWS secret access key, in a text that also names AWS or holds a key id. A URL
    password, a Bearer or Authorization token, and a private key in PEM form with its last
    line.
  - A value that stands with a name, when the name says secret or, on a line of its own,
    the value looks random, unless it reads as ordinary code or words. Name and value are
    read on a `.env` or config line (in a diff, in what `grep` prints, as a comment and
    before one as well), in JSON and in code, after other words at the end of a line
    (`API key: ...`), and in a command: a variable, an option, a header, a cookie, a part
    of an address.
  - The same in structured data: an observation's `metadata={"password": "..."}`, a verifier's
    `metrics`, sampling settings. There only a name with a word for a secret in it counts, such
    as `client_secret` or `API_KEY`, and under `token` alone only a random key. If your gym has
    such a field for data of its own, say the `secret` word of a game, give it another name: its
    value is hidden too.
  - A quoted value with blanks in it, under a name that ends in a word for a secret, if it
    can be no label: four groups of four, as app passwords have them (`"abcd efgh ijkl
    mnop"`), or letters and digits mixed in a third of its words or more. On a line such as
    `DB_PASSWORD="plum Orbit 7 kettle"` it is any, unless it has a word or a sign that a
    placeholder, a message or a reference has: `your`, `change`, `here`, `password`, `$`,
    `<` and the like.

  Keys that are pressed (`"key": "Shift+Tab"`), the id of a record under `key` (`INV0001234`,
  or one of MongoDB) and what asks for the next page of a list (`nextPageToken`, `end_cursor`)
  stay as they are. In a text, a UUID under `key` does not: some services give those out as keys.

  Once the values found are hidden, the text is read again: a token right after a hidden
  value (`[REDACTED]ghp_...`) is found then, and so is the whole value of a config line
  that holds `[REDACTED]` beside other text, whatever its name. It is read again once, so
  a value glued three deep (a token glued to an AWS key that is glued to a password found
  by its name) is hidden only when the trace is redacted again, as an export or a dataset
  build does.
- **What stays readable**, even if it is a secret:
  - **A step's action, whole:** a command such as `export API_KEY=...`, the text of a file
    it writes, what it types on a desktop, a tool's arguments, the final reply. The output
    of the step and the messages beside it are redacted.
  - **What a screenshot shows.** The picture is written as it is.
  - **An output that is the secret alone**, as after `printenv API_KEY` or
    `aws configure get aws_secret_access_key`, if it is no token of a known kind. Each
    text is read by itself, and the name stands in another one.
  - **Most values with a blank in them.** In JSON, YAML and code
    `password: "plum Orbit 7 kettle"` reads like a label ("at least 8 characters"), and so
    does a passphrase of plain words. Without quotes at most the first part is hidden.
  - **In structured data,** a list, an object or a number under a name, such as
    `{"passwords": ["..."]}`, `{"password": {"value": "..."}}` or `{"password": 481516234299}`,
    and any value under a name that says `key` but nothing of a secret, such as `key` alone or
    `sort_key`, or that is for a page of results, such as `nextPageToken`.
  - **A token of any other kind** with no name beside it: one of another service, or one
    without letters of its own in front, such as an auth token of Twilio, or the last part of
    a Slack webhook's address.
  - **In the middle of a line**, without quotes and with a blank beside the sign
    (`the file says token = ... and more`, `user: app, password: ..., host: db`): all but
    a random key under a name that ends in a word for a secret, such as `DB_PASSWORD` or
    `API_KEY`. Most values there are variables, types or words. So a password made of
    words, a key of letters alone and many a short password stay, and so does a random
    key under a name such as `STRIPE_KEY` or `storage_key`, since a cache key looks the
    same.
  - **Many other forms**, for example: a value that a command puts in
    (`sed -i 's/DB_PASSWORD=.*/DB_PASSWORD=.../' .env`), a table or columns
    (`| password | ... |`, `vault kv get`), a list or a call in code
    (`("password", "...")`, `[]byte("...")`), a value on the line after its name, a
    default in `${NAME:-...}`, a sentence (`the password is ...`), a value with no name
    beside it, as after `curl -u app:` or `mysql -p`, and a key written only in hex or
    base64, percent-escaped or split over lines, unless it stands with such a name.
- **Once a value is found:** it is replaced wherever it appears in the keys and strings
  of that event and of every event written after it, the schema's own aside: bare,
  inside a longer word, percent-escaped, in its hex and base64 forms, split over lines,
  and with colour codes in it. A common word found as a value goes too: after a config line
  `password: timestamp`, each later `timestamp` in a text is `[REDACTED]`, while the
  field named `timestamp` stays. There is one exception: a value of plain words
  (`petclinic`, `correct-horse-battery`) that stood in another form than such a plain
  line, as in `docker run -e DB_PASSWORD=petclinic`, a diff or a compose file's list, is
  hidden only beside its name. So a weak password stays readable where it stands without
  its name, and so do paths such as `samples/petclinic`. One digit makes a value more
  than words. Values that overlap where they appear (one starts inside the other) are
  hidden whole. Events already written are not redacted again, so a value written bare
  before the line that reveals it stays in the file and in `tr.trace`.
- **Provider payloads:** a message whose content is a JSON object, such as a model's full
  response, is redacted as a free-form field, keys and strings, together with its raw
  text, as a CLI's JSON output is: a value only the raw text shows (a `"name": "value"`
  line of indented JSON) is found there and hidden in the payload too. A payload is
  text, so its numbers are redacted as well, as are those of a JSON line of a CLI's
  output: one that holds a found value, or equals a found value that is a number of
  eight or more digits before the decimal point however either is written
  (`4.9217366183e10` and `49217366183` alike), becomes the string `"[REDACTED]"`. A
  smaller found number is only replaced as written, as a value shorter than eight
  characters is, its quotes, commas, `+` and backslashes not counted (`aB3,x9Kz`):
  small numbers fill ordinary output, and a CLI step verifier reads the
  redacted output, so a model that writes `TOKEN=0.00000000` must not blank every `0` in
  it. The payload is written again as compact JSON when that changed it. Otherwise its
  raw text is kept, redacted where only the raw text showed a value, which can leave it
  no longer JSON. Content with a repeated key is not read as JSON (the parse would drop
  a value), so it is redacted as text.
- **Written whole:** a step's action, which a replay runs again exactly as the agent sent
  it (a tool or computer call, a CLI command, a single-turn reply's graded code, or the
  whole reply, key included, when it has no code fence), and screenshots, which are image
  data that redaction cannot read and could only break.
- **If redaction fails:** each key and string of that event it would redact is written as
  `[REDACTED]`, so the recording and the grade go on, and a warning names the error's
  type and how many it replaced, never what they held. An episode that can't be redacted
  even so (its observation metadata nested deeper than pydantic serializes, say) is not
  stored: `record_episode` raises `ValueError`, and `POST /api/episodes` answers 422. A
  run the DeepGym UI stores keeps its verdict even then: a result whose metrics are nested
  that deeply is stored without them.
- **Everything that leaves the run:** the same redaction also gives `tr.trace`,
  `tr.trajectory` and the built-in agents' `AgentResult.trajectory`, the API tool and
  computer-use agents' `AgentResult.messages`, `final_text` and `error` (redacted as one
  event), a trace or trajectory passed to `record_episode`, an episode posted to
  `POST /api/episodes`, what the DeepGym UI stores of a run (its result and error) and of
  a job episode (its error and its grade's error type, a grade with its error as one
  event, and an error that came once its trace began, as the trace holds it or would,
  redacted with all the episode showed), every export, and a dataset, which is hashed as
  it is written.
  The run itself still works on unredacted text: the
  model gets its own conversation back as it was, the final verifier reads an API tool or
  computer-use agent's reply whole (a Claude Code or Codex reply with only the run's own
  secrets redacted, see below), and `score()` returns the verifier's result whole.
  So a reply that held such a value cannot be graded again from the trace.
- **Claude Code and Codex:** their events and output are redacted as they arrive, each
  event on its own, with the provider key (and Claude Code's workspace id, or a host
  relay's credentials) as well, and the events again as one stream when the run ends (see
  [Where the provider key goes](agent-harnesses.md#where-the-provider-key-goes)). Their
  final reply reaches the final verifier with only those secrets of the run redacted, a
  copy split over events included: a task whose answer holds a value that looks like a
  credential is graded on that value. A run that fails in the sandbox (its supervision or
  its cleanup) after replying never reaches the final verifier: `score()` returns the
  result that failure fixed, the agent's judged 0 (`policy_sandbox_failure`) or no verdict
  for a provider or network failure (but for a poll the sandbox provider garbled, and one
  that holds up the polls of a run with no deadline for two minutes while the host is
  awake: see [agent harnesses](agent-harnesses.md)), whatever the reply said.
  Every copy that is kept (`AgentResult.final_text`,
  `AgentResult.error` when it is the CLI's own words, such as a refusal, the trace's final
  reply, a stored episode, an export) is redacted against all the run printed, its stderr
  and lines that are no event or too deep to keep as one included, also when the run
  failed: a value found anywhere in it, such as a `.env` line a tool printed, is
  `[REDACTED]` in the reply too, and in every stored event and the step's output. A line
  that holds a JSON array is read through its parse and as text, as an object line is;
  any other line is read as text. Each value the run hid is then hidden in every record
  the trace writes after the run as well (its final reply, the verifier's output), in
  `tr.trace` and what `record_episode(tr.trace)` stores, and in a redacted copy of the
  session's trajectory and its grade, such as `record_episode(trajectory, result)` stores.
  A run that fails (its supervisor dies or reports an error, the sandbox's lifetime ends,
  or the agent's stop fails after the reply) hides them the same way: what it showed
  before it failed, and what its supervisor's error showed, join the trajectory's values.
  The session's trajectory keeps those values in a private attribute, read as
  `trajectory.hidden`: no dump, repr, `vars()`, `dict()` or iteration shows them, and a
  copy made in the process keeps them, a redacted one too, such as the trajectory of the
  agent's result: `record_episode(result.trajectory, grade)` hides them. A pickle leaves
  them out, so none of them reaches another process. Record an episode in the process that
  ran it: a trajectory pickled to another process, or loaded from JSON, brings none of
  them, and a grade recorded with it there hides only what detection finds in it and in the
  trajectory. So a token glued to a hidden value is stored bare when the grade prints it in
  a form detection does not read alone: wrapped over two lines, in base64 or hex, or glued
  to the run's key. 0.8.2 hid the wrapped, base64 and hex forms when the session's own
  trajectory showed the token on stderr or a JSON array line, since its step output showed
  the token bare there and redacting the trajectory found it; of the form glued to the
  run's key it hid the token and left the key bare. This version stores all of them bare in
  that flow, the key with the token too: its step output hides the token, and the values
  never leave the process. DeepGym's own code passes no such trajectory to `record_episode`.

Message token ids are numbers and are kept: a redacted message's token ids still encode
what the model wrote.

## On disk

Each event is appended to `~/.deepgym/traces/<trace_id>.jsonl` (or
`$DEEPGYM_TRACES_DIR`) and flushed as it happens, so an exception or a killed process
keeps the steps taken so far, and a trace that was never scored is `incomplete`.
`deepgym.traces.load_trace(path)` reads one back; `path` is a `pathlib.Path`.

`deepgym screen` and the jobs of the DeepGym UI save their traces there too. An attempt with
a single answer is written once it ends, so a killed process leaves nothing of it. A trainer,
`deepgym run` and `deepgym run-batch` save no traces.

`record_episode(tr.trace)` from `deepgym.console` also stores it in the
[DeepGym UI](console.md), where episodes can be replayed step by step. Scores and expert
marks on a trace or one of its steps are stored as [labels](labels.md).

## Grade saved answers again

A trace keeps the score that its gym gave at the time. When the gym's verifier or DeepGym itself has
changed since, this program grades the saved answers again. Save it as `grade_again.py`:

```python
import sys
from pathlib import Path

from deepgym import DeepGym, load_environment
from deepgym.registry import load_environment_dir
from deepgym.traces import is_trace_file, load_trace, traces_dir

gym, mode = sys.argv[1:]
env = load_environment_dir(Path(gym)) if Path(gym).is_dir() else load_environment(gym)
saved = (load_trace(path) for path in traces_dir().glob('*.jsonl') if is_trace_file(path))
traces = [
    trace
    for trace in saved
    if trace.provenance.env.name == env.name
    and [(step.action.action_type, step.applied) for step in trace.steps] == [('code', True)]
]
answers = [trace.steps[0].action.content for trace in traces]
for trace, now in zip(traces, DeepGym(mode=mode).run_batch(env, answers).results, strict=True):
    before, after = (
        result.score if result and result.has_verdict else 'no verdict'
        for result in (trace.result, now)
    )
    print(f'{trace.trace_id}: {before} before, {after} now')
```

Give it the gym's folder or name, and the [mode](sandboxes.md#providers) that you run it with:

```bash
python grade_again.py ./my_gym docker
```

- It is for answers given in one turn. When an agent works in a sandbox, the answer is what it does
  there, so such runs are left out.
- It finds the answers that `deepgym screen` and jobs in the DeepGym UI have saved, and prints
  nothing if there are none. Runs without a whole answer, such as a refusal, are left out too.
- It changes no trace.
- A run that you started in the DeepGym UI has **Run again** on its page.

## Export

```bash
deepgym traces export --format jsonl --out traces.jsonl
deepgym traces export --format parquet --rows rl --out rl.parquet
deepgym traces export --format atif --out atif/ --only-valid
```

The first writes whole traces, the second rows for verl and TRL, and the third ATIF documents.

- Export reads the DeepGym UI's database and the traces directory, or the sources named with
  `--db` and `--traces`. A trace stored in both is exported once, and refused if the
  copies disagree.
- `--rows rl` rows and trace-shaped Parquet rows have `truncated`, true when the run was
  cut short (a budget, the output limit, a token limit or the environment's `max_steps`):
  its last step's done flag then doesn't mean the agent finished.
- A trace without a verdict is exported with `has_verdict: false`, or left out with
  `--only-valid`. `--rows rl` rows and trace-shaped Parquet rows give it a null reward;
  whole-trace JSONL and ATIF (under `extra.deepgym`) keep the result as recorded, with
  its placeholder score of 0.0.
- `--rows rl` writes one conversation per trace: `messages` (each step's, then those no
  step followed), `reward`, `step_rewards`,
  the unattached usage and cost, the `usage` and `cost_usd` totals, `usage_complete`, and
  `steps` (every action with its observation text and screenshot, done flag, exit code,
  error, step reward, usage, cost and the index of the reply that produced it). It skips
  traces with no model messages at all or with a turn that has none, which leaves out
  runs by Claude Code and Codex, and computer-use runs an earlier deepgym traced without
  their messages. A run that ended without
  acting (the model refused, or answered at once) is a row with empty `steps`.
- Each message in an RL row keeps its token ids, logprobs and `weight_version` where
  recorded. The row's `logprobs_complete` is true only when every assistant message has
  token ids and logprobs, neither of them empty, and there is at least one, so a trainer
  can use the row without tokenizing it again. The export says how many rows have it
  false. Rows from the agents in `deepgym.agents` are never complete: they call hosted
  models and record no token data.
- Trace-shaped Parquet rows have `usage`, `cost_usd` and `usage_complete` columns.
- `--format atif` writes one ATIF v1.7 (Agent Trajectory Interchange Format) document per
  trace, with one agent step per turn and a tool call and result per action. A turn's
  usage goes in its agent step `metrics`, whose `llm_call_count` is the number of replies
  in the turn (null for a turn with no recorded messages, as a CLI run's), and the
  totals in `final_metrics`; when some usage is on no step, the root `notes` say
  `final_metrics` include it. Messages no step followed come last, one step each. ATIF's prompt tokens count every input token, cached and cache-written ones
  too, and cache writes and reasoning tokens, which ATIF has no field for, go in
  `metrics.extra`. A message's weight version goes in its step's `extra.weight_version`.
  It refuses a non-empty directory, so stale documents never mix in. The
  mapping is documented in the `deepgym.traces.atif` module.
- Exports are strict JSON: a NaN in verifier output becomes null.
- Parquet needs `pip install "deepgym[traces]"`.

From Python, `deepgym.traces.export_traces(traces, fmt, out, rows=..., only_valid=...)`
does the same for a list of traces; `out` is a `pathlib.Path`.
