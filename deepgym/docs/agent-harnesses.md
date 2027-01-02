# Agent harnesses

`deepgym.agents` supplies `AnthropicComputerAgent`, `OpenAIComputerAgent`,
`AnthropicToolAgent`, `OpenAIToolAgent`, `ClaudeCodeAgent`, and `CodexAgent`. Each implements
`run(session, initial, *, task, budget) -> AgentResult`. Start the Session first;
the caller owns grading and cleanup. `DeepGym.run_episode(env, agent, budget=...)`
does that lifecycle and returns `(AgentResult, RunResult)`. Its existing callable
interface still returns `(Trajectory, RunResult)`. `ClaudeCodeAgent` and `CodexAgent`
drive the Claude Code and Codex CLIs inside the sandbox; there is no Claude Agent SDK
integration. The computer agents and the API tool agents run on the host and drive the
sandbox through the Session.

Every agent hands the last thing the model said to the session as the reply the final
verifier can read, so a task can be graded on the answer the agent gave; its
`AgentResult.final_text` keeps that reply redacted (see
[Credentials in traces](traces.md#credentials-in-traces)). An agent that gives no reply
leaves that file empty. See
[grading the agent's reply](environments/sessions.md#grading-the-agents-reply).

An episode that stops through nothing the policy did gets no verdict, never a 0 (but see
the CLI `provider_error` rule below):
`termination_reason` is `provider_error` when the model provider or the network failed (a
dropped or cut stream, a 5xx, 429 or overloaded error, an answer that is not the API's,
such as a gateway's page or a response without its token usage), when the provider turned
down the account (its key, its credit, a spend limit), or when it refused the task before
any model output of a Claude Code run,
`setup_error` when the harness never started the model (its CLI failed its version check, on
the agent's first action: see [CLI isolation](#cli-isolation-and-its-exposure)), its first
model call failed in any other way (see below) or the model's server did not keep a response
that an OpenAI agent goes on from (see
[Servers that keep no responses](#servers-that-keep-no-responses)), and
`model_mismatch` when a CLI agent's reply came from another model than the one requested
and nothing the policy did can be behind that (see
[Which model answered](#which-model-answered)). The
session is then abandoned, so `run_episode`, or `score()` under `dg.trace()`, returns
`has_verdict=False` with that `error_type`, whatever state the policy reached. Every other
reason is scored, including a reply the provider cut at a token limit.

A run that hit a bound is graded as the state stood and marked cut short
(`truncated=True`):

- `token_limit`: the provider ended a reply at a token limit, and the run could not go
  on from it. That is an OpenAI response `incomplete` for `max_output_tokens`, an
  Anthropic reply stopped by `max_tokens` with a tool call unfinished, or an Anthropic
  reply stopped by `model_context_window_exceeded`. `max_tokens` is the model's maximum
  unless you give an Anthropic agent a lower one, which is then the limit a reply ends
  at. A policy that writes until the limit is scored on the state it left, like any
  other. A cut reply that also used up a budget ends the run with that budget's reason.
- `turn_budget`, `time_budget`, `cost_budget`: a limit of the caller's `Budget` ran out.
- `output_limit`: a CLI run printed more than the host keeps, or a `Budget` with
  `stop_on_output_limit` set, as [`deepgym screen`](screen.md) uses, stopped the run at a
  reply the provider cut. That run never ends as `token_limit`. A screen report scores an
  `output_limit` attempt 0 whatever the session's grade was (see
  [Read the report](screen.md#read-the-report)).

A CLI agent tells these apart by the HTTP status its CLI reports for the failed model call:
Claude Code in `api_error_status` of its result, Codex in the message of `turn.failed`
(`unexpected status 401 ...`, `exceeded retry limit, last status: 429 ...`). A 401, 402,
403, 429 or 5xx is a `provider_error` at any point, the same statuses an API agent's
failed call gets no verdict for (`deepgym.exceptions.is_provider_fault_status`), unless
the error's code names a safety block. An API agent's call that ended in a 408 or 409 gets
none either, since both SDKs send such a call again, as after a rate limit. Any
other status before the model's first output, such as the 400 for a bad header, is a
`setup_error`; after it the run is scored, because the conversation the policy built may
be what the provider turned down. The one exception
is a request OpenAI's safety system blocked, with one of the three codes below. Codex
prints neither the code nor the status, only the provider's words or, if it sent none, its
own. They start with `This content was flagged for possible cybersecurity risk.` or
`This request has been flagged for possible cybersecurity risk.`, for biology with the
same two and `biological risk`, and for the agent's actions with
`This request was blocked due to a misalignment policy violation.`, which is Codex's own
sentence. Before Codex has printed any output of the model, such a run ends as
`provider_error` on the agent's first action, with no verdict and an `error` that starts
with `Task triggers provider safety`, and on a later one as `error`, scored. After such
output it ends as `safety_check` and is scored. Codex does not print what a block cuts off
in its first answer, so such a run has no verdict either, where an API agent's is scored.

Codex words some failures without the number, and each is read as the status it came
with: an HTTP 500 (`We’re currently experiencing high demand, which may cause temporary
errors.`), a 503 whose code is `server_is_overloaded` (`Selected model is at capacity.
Please try a different model.`) or `policy_capacity_unavailable` (`Policy-restricted
capacity is unavailable. ...`), a 429 whose code is `flex_unavailable` (`Flex capacity
unavailable.`), a 403 with a page of Cloudflare's (`Access blocked by Cloudflare. ...`), a
rate limit the provider sends as a 503 or inside a stream (`rate limit exceeded: ...`), a
server error inside a stream (`stream disconnected before completion: An error occurred
while processing your request. ...`), and an HTTP 400, which comes out as the provider's
error body and nothing else. A model the provider does not know comes out as the
provider's own message with no status. Claude Code gives no status for an HTTP 200 that holds none of the provider's
answers, such as a gateway's page. It says `API Error: API returned an empty or malformed
response (HTTP 200) ...`. DeepGym chose to read that as it reads a 5xx, so the run ends as
`provider_error`.

One refusal is never the policy's, whatever its status and whenever it comes: the provider
turned the account down, because it is out of credit or over a spend limit. Such a call
ends the run as `provider_error`, so an account that runs dry does not score the episodes
in flight as 0. Claude Code reports no credit as an HTTP 400 like any bad request, and
names it only in `error` of the message it writes about the failed call (`billing_error`).
A spend limit the account's owner set is a 400 too, with the provider's words
(`API Error: 400 You have reached your specified API usage limits ...`). Codex prints a
sentence of its own with no status, for an API key's account (`Quota exceeded. Check your
plan and billing details.`, `Your API project has reached its spend limit.`) and for a
ChatGPT plan that is used up, out of credits or at its spend cap (`You’ve hit your usage
limit. ...`). For an HTTP 400 it prints the provider's error body, whose `type` or `code`
names the refusal (`insufficient_quota`, `billing_hard_limit_reached`, a spend limit code).
Any other failure that a CLI reports with no status after the model's first output, a dropped
stream for one, is still scored, and so is a gateway's spend limit in the gateway's own words,
which Codex prints without its code.

What happens before the model has said or done anything is never the policy's. So a model
call that fails before that gives no verdict, whatever the reason: a wrong model name, a
request the provider turned down, a stream that broke off. If none of the reasons above
names it, the run ends as `setup_error`. This holds for every agent and for a single-turn
reply. The model's first output is any reasoning, message or action, and an earlier step in
the session counts as one, too. Two cases are easy to mix up:

- A prompt that is longer than the model's context gives no verdict, because the gym asks for
  more than the model can read.
- A first reply that is all thinking and runs into its output limit is graded, because that
  end is the model's own, even if the CLI shows nothing of the reply.

The second also goes for a reply that fills the model's context window, that a content filter
cuts or holds back, or that the CLI can't use, such as a tool call it can't parse. A CLI that
stops without a word about a failed request is graded, too.

One provider stop depends on what came before it. OpenAI's safety system can block a
request of `OpenAIToolAgent` or `OpenAIComputerAgent` for three reasons: cybersecurity
(error code `cyber_policy`), biology (`bio_policy`) or what the agent did
(`misalignment_policy_violation`). The response fails, or the request is refused with an
HTTP 400 or 403. What decides is the first model output: any reasoning, message or
action, in an earlier reply of the run or in the blocked response itself. A step that the
session took before the run counts too, as for Codex. After the first output, the
conversation set the block off, often the policy's own calls. The run ends as
`safety_check`, and the state it reached is scored, as it is after a refusal. A block
with only the task before it is the task's doing: the run ends as `provider_error` with
no verdict, and its `error` starts with `Task triggers provider safety`, so the gym's
owner can find the task and change it. A single-turn reply has no earlier reply, so only
output in the blocked response itself counts. With output there, the reply fails with a
verdict, as a refused one does; with none, it has no verdict. The CLI agents apply the
same rule to a safety reroute on the agent's first action; on a later one a reroute before
the first output ends as `error`, scored (see [Which model answered](#which-model-answered)).

An Anthropic key that belongs to a user, not to one workspace, is accepted only when each
request names the workspace. Set `ANTHROPIC_WORKSPACE_ID` and every Anthropic client the
library makes on the host sends it as the `anthropic-workspace-id` header: the computer and
API tool agents, single-turn replies, the LLM attack testers, exploit discovery, and the
rubric judge. A client that signs in with an API key does not send it to another endpoint:
one named by the judge's `base_url` or by the SDK's own `ANTHROPIC_BASE_URL`, when its host
is not `api.anthropic.com`. A client that signs in with an SDK login profile also gets a
workspace header from the SDK itself, wherever it points: the profile's workspace or, when
the profile names none, `ANTHROPIC_WORKSPACE_ID`.
Leave it unset for a workspace key. The Claude Code CLI makes its own requests inside the
sandbox, so `ClaudeCodeAgent` hands it the same workspace: the CLI's environment gets
`ANTHROPIC_CUSTOM_HEADERS` with that one header, and nothing else may be put in it.

Computer agents need the `anthropic` or `openai` optional extra, respectively.
Imports stay lazy. Choose a model supporting Anthropic's
`computer_toolset_20260801` or OpenAI's Responses `computer` tool. Provider keys stay
in the host process for these two agents. Unsupported mouse buttons, modifiers,
curved drag paths, and other unrepresentable actions produce explicit tool errors.
Pending OpenAI safety checks stop the run without executing their actions.

```python
from deepgym import DeepGym
from deepgym.agents import AnthropicComputerAgent

# env is an already-defined ComputerUseEnvironment.
result, grade = DeepGym(mode='daytona').run_episode(
    env,
    AnthropicComputerAgent(model='your-computer-capable-model'),
)
```

The harness limits nothing unless you ask. With no `budget`, or a plain `Budget()`, a run
has no turn, time or USD limit, and a CLI gets no deadline. Pass
`budget=Budget(max_turns=..., max_seconds=..., max_cost_usd=...)` to set any of the three.
Each is on its own: setting one no longer brings a default for another. A run that
`max_turns` or `max_cost_usd` stops is graded as it stands, with `truncated` set. So is a
CLI run that `max_seconds` stops, and a computer or API tool agent that `max_seconds` stops
between two actions. If one of those agents has an action still running when `max_seconds`
runs out, the action fails and the run ends there, also with `truncated` set. An API tool
agent is then graded 0 (`policy_sandbox_failure`). So is a computer agent whose desktop
answers after the deadline; when the deadline cuts the request to the desktop itself, the
run has no verdict (`sandbox_error`; on a
[desktop](environments/computer-use.md#desktop-failures) once the agent's first action is
sent, a judged 0, `desktop_action_failure`). Console jobs with a CLI agent still require an
explicit deadline.

With no budget, these still end or hold a run:

- The environment's `max_steps`, where it sets one (by default there is no step limit).
  The episode ends there and is graded as it stands, marked `truncated` unless the agent
  ended it at that step itself. A CLI run is one step, so this never ends it.
- The sandbox's lifetime. A Modal sandbox lives 24 hours, the longest Modal allows. An E2B
  sandbox lives 24 hours where the account's plan allows it, as a Pro plan does. A plan
  that allows less (a Hobby plan allows one hour) gets its own limit: E2B refuses the 24
  hours and names that limit, the sandbox is opened with it, and a warning in the log says
  so. A session's result records the lifetime in `sandbox_lifetime_s`, in seconds, and a
  trace keeps it with the result. A run still going at the end of the lifetime ends as
  `error`: graded 0 and marked
  `truncated` if the agent's own actions took at least half of the session's time,
  otherwise with no verdict. A CLI run's time counts as the agent's own, from its start to
  its end. Where the provider reports that end as a lost connection, the run has no verdict
  either way. Neither provider can host a desktop, so no computer agent runs there.
- Daytona's idle stop, when the host cannot reach Daytona. A Daytona sandbox has no fixed
  lifetime, but Daytona stops one that gets no call for 15 minutes and deletes a session's
  when it stops. An open session reports activity every four minutes, so a wait on one
  long model reply does not cost the run its sandbox. If no report reaches Daytona for 15
  minutes, the sandbox is removed all the same, and the next action that finds it gone is
  graded 0 (`policy_sandbox_failure`). The reports stop when the session is closed, when
  the host process dies and when it drops the session without closing it, and Daytona
  then removes a sandbox that was left behind.
- A CLI that prints more than 256 MiB stops as `output_limit` and is graded with
  `truncated` set.
- The host polls the sandbox for the CLI's output and status 0.1 s after each poll ends, so
  an hour-long run sends thousands of polls. A poll does the same when it runs twice, so
  one the sandbox provider lost in transport is sent again, for up to 60 seconds, with one
  warning in the log; when that runs out, the run has no verdict and its error names the
  60 seconds. A run due to stop, at its deadline or a budget, sends each poll once: its
  supervisor then has 20 seconds to stop the CLI, and one that does not is a judged 0. The
  host cannot tell a lost poll from a supervisor that hangs, so a poll lost then ends the
  run with no verdict. Either is a judged 0 instead if an E2B sandbox is measured to be broken
  (see the [reward contract](training/reward-contract.md)). The cleanup of a run that did not
  finish (one stopped with Ctrl-C, say) sends each call once.
- A CLI run with no deadline stops as `provider_error` once the host has not polled the
  sandbox for two minutes. It has no verdict only if the host's own clocks show it slept at
  least 115 s between one poll and the next (a laptop that went to sleep, say), its wall
  clock running on while its monotonic clock stopped, and it read the stop at most 30 s
  after its clocks showed that sleep. Otherwise the run is graded 0
  (`policy_sandbox_failure`): so is a host that only fell behind, because the CLI printed a
  lot or the sandbox was starved of CPU, which moves both clocks, and a host that was awake
  but stalled (a stopped process, or a network outage that held up its polls). A Windows
  host, on any Python, has a monotonic clock that counts standby and hibernation, so a real
  sleep there is graded 0 too; macOS and Linux stop it. A run with a deadline never stops
  this way.
- A CLI whose supervisor process in the sandbox does not start, or dies before it starts
  the CLI, has no verdict on the agent's first action only; after an earlier step it is
  graded 0 (`policy_sandbox_failure`), as is one that dies after it started the CLI: the
  model's own commands may be why (memory, disk, processes), and the host cannot tell a
  death before the model's first reply from a later one. Output the host has read counts as
  the CLI started. So is a poll of the supervisor that the host cannot read, once a poll
  saw the CLI start or brought the host any of its output, or after an earlier step
  (`CLI supervision failed: its status is malformed`); before that, when the agent can't
  have acted, it has no verdict. No supervisor or poll prints one: only root in the sandbox,
  or a sandbox provider that garbled the poll's output, makes it.
- In DeepGym's sandboxes the supervisor's folder is root's and the agent's processes run as
  another user with no capabilities, so the agent can't write the supervisor's status or
  its stop file without root. The checks against a status the agent wrote (its shape, a
  stop the host did not ask for) are defense in depth, for a setup where it can write that
  folder. A status its use of the sandbox shapes (a version check its load makes time out,
  a setup its full disk makes fail) is what the first-action rules are for: it is scored once
  the agent has acted. The CLI's own output is written by the CLI, which runs as the agent's
  user, but the agent's other processes, its own tools or ones an earlier step left running,
  can't get into the CLI's process (see
  [Where the provider key goes](#where-the-provider-key-goes)). A model read from that
  output is still judged by when it came (see [Which model answered](#which-model-answered)),
  which also covers a command line that starts the CLI through a wrapper.
- Provider calls are sent with no timeout, so a connection that stalls without closing
  holds a host-side agent until it returns.
- An API tool agent reminds a model that replies without a tool call and asks again, and
  the Anthropic computer agent asks a model to continue after a reply cut at its output
  limit. A model that keeps doing either is asked without end: set `max_turns` or
  `max_cost_usd` where that can happen.

Every agent asks for its top reasoning effort by default. The computer and API tool agents
send `max` as Anthropic's `output_config.effort` or OpenAI's `reasoning.effort`; `effort`
sets another level and `effort=None` sends no setting. For a model that does not accept
`max`, give the highest level it has, or for OpenAI `effort=OpenAIMaximum()` (in
`deepgym.agents.providers`), which tries `ultra`, then `max`, then each lower level, and
keeps the first the model accepts. It asks a model that has no effort levels without one, and
without a summary of its reasoning if the model has none of these either. Claude Haiku 4.5 has no
levels either: with `effort=None`, `max_tokens=64_000` and `thinking_tokens=63_999` it may think for
as long as its output limit lets it. Claude Code is started with `--effort max`;
`anthropic_effort` sets another level. Codex is started at the top level that its own
bundled catalog lists for the model. The supervisor reads the catalog inside the sandbox
and adds the level to the command line there, so the action's recorded command line does
not show it: the step's observation metadata records it as `reasoning_effort`. For Codex
`max` ranks first, then `ultra`, then `xhigh`. `ultra` is Codex's proactive delegation
mode: Codex may then start agents of its own without being asked, and for a model whose
catalog entry sets `multi_agent_reasoning_effort` its requests ask for that level, which
can be lower than `max`. So it is chosen only for a model that lists no `max`. At `max`
Codex still has its agent tools, and is told to use them only where the task, an
`AGENTS.md` or a skill asks for agents. A model the catalog does not list ends as
`setup_error` on the agent's first action, and is graded 0 once the agent has acted, as a
[version error](#cli-isolation-and-its-exposure) is. A level the catalog calls `persistent`
ranks last: it is a mode, not a depth, which Codex sends to the API as the effort
`disabled`, and in which the catalog gives the model a 24 hour time budget.
The supervisor also asks Codex for the largest context window the catalog lists for the
model (`max_context_window`): 872,000 tokens for `gpt-6.3-astra` in Codex 0.180.0, which
uses 272,000 unless told. A model whose entry lists none gets the window in
`deepgym._cli_worker.CONTEXT_WINDOWS` (1,000,000 for `gpt-6.3-astra`), or keeps the CLI's.
Codex compacts the conversation before it fills that window.
`maximum_effort=False` leaves either CLI its own default effort, and Codex its own window.

Both CLIs read the task from their stdin, so that a long one starts too and no other process finds
the CLI by a word of the task. The action's recorded command line still ends with `--` and the
task: started like that, with nothing on stdin, the CLI does the same, if the task is shorter than
128 KiB. For longer ones the limits of the model's context window and of the CLIs themselves hold:
Claude Code 2.1.352 reads up to 10 MB, and Codex 0.180.0 up to 1,048,576 characters.

The OpenAI computer and API tool agents ask for no summary of the model's reasoning unless
`reasoning_summary=True`. Switched on, they send `reasoning.summary` `auto`, and each
response the trace keeps holds the summary, so a reader can see why a step was taken.
OpenAI refuses a summary to an organization it has not verified, with a 400 whose `param`
is `reasoning.summary`: such a run ends as `setup_error` at whatever turn, with no verdict,
since it is the harness's setting and not anything the policy did. Any other 400 keeps its
ending, one whose message mentions a summary too, and with the switch off nothing changes.

For computer agents,
a turn is one provider request. For Claude Code it is a unique assistant message;
for Codex it is a completed activity item (message, reasoning, or tool), because
Codex's JSON `turn` covers the entire invocation. An item in which Codex names a call and
nothing else (`tool_call`, `sub_agent_activity`) is no turn, nor is a notice of the CLI's
own. Codex prints such items since 0.178.0: one around the commands its code tool runs,
which have items of their own, and one for each call it printed nothing of before, such as
a wait or a look at an image. So a run has the same turns, and `max_turns` stops it at the
same one, whichever release ran it. These units are deliberately
different and are not suitable for cross-provider model-call comparisons.

`TokenPrices` requires all four token-category rates and a dated source. Each rate
is a number from 0 to 10,000 USD per million tokens (`MAX_USD_PER_MILLION`, far above
any list price), never a bool or a number written as text, and an unknown key is
refused. No price is guessed from a mutable model name. Costs distinguish caller-rate estimates,
CLI-reported totals, and unavailable accounting. USD caps stop work when observed
usage crosses the threshold; one in-flight response and polling latency can
overshoot it. Computer agents let the SDK retry connection drops, 429s and 5xx responses up to 4 times with backoff; a retried request may be billed twice. Failed requests may have unknown
billing. Wall limits include provider time and actions; transport timeouts and
cleanup introduce bounded overhead rather than a precise real-time interrupt.

A Claude Code run's token totals are the CLI's own: the per-model totals in its `result`
event (`modelUsage`). In recordings of the pinned release they count every model call of
the run, a subagent's included, the same calls that `total_cost_usd` prices. The `usage`
in a `result` is one turn of the main thread only. Claude Code runs a subagent in the
background unless the model asks otherwise, and such a run has a `result` for each of its
turns.

A Codex run's token totals are those of its main agent. In recordings of 0.177.4 and 0.180.0
the calls of an agent it started are not in them, nor is the call in which OpenAI shortens a
conversation that fills the context window, so a cost estimated from them is too low for such
a run.

Codex rejects every finite `max_cost_usd` before launch: usage arrives only at the
end of its task. Claude accepts a dollar cap only with explicit `TokenPrices` and
stops from per-message usage; missing usage fails closed. Its native dollar-budget
flag is an additional control. Turn caps are enforced by the library; the adapter
does not rely on undocumented CLI flags. Interrupted accounting may be incomplete.

Codex standalone `error` frames do not terminate a run: an older local exec exporter
forwards retry notifications without their retry flag. The exact pinned release's
retry emission is **not confirmed**. Terminal events/process exit decide failure,
with the wall deadline, where one is set, as the bound. Terminal failures with recognized
structured provider codes use `provider_error`. A failure with a message only, or with an
unknown code, is read for the HTTP status its message names or stands for, or the refused
account it names, as described near the top of this page; any other message remains
`error`, whatever its prose. Evidence and fixture limits are recorded in `tests/agents/fixtures/README.md`.

### Servers that keep no responses

`OpenAIToolAgent` (`openai-tool`) needs nothing from a server but OpenAI's Responses API
(`OPENAI_BASE_URL`), as each request holds the whole conversation, the model's reasoning included.
Tried with vLLM 0.36.0, llama.cpp, Ollama 0.40.0 and LiteLLM 1.83.14 to 1.116.0. In front of Claude,
use LiteLLM 1.108.0 or newer: some older versions leave out Claude's earlier thoughts or repeat its
commands, and Claude's API can refuse that.

Only OpenAI's own server, at `openai.com` or `openai.azure.com`, gets just what is new and the name
of its last response (`previous_response_id`). So does a gateway from the moment it refuses an item
that it gave itself, as one in front of several deployments can. LiteLLM's
`responses_api_deployment_check` sends such a request to the deployment that gave the response.

`OpenAIComputerAgent` (`openai-computer`) always names the last response. It needs an API that has
OpenAI's computer tool. vLLM takes that tool and ignores it.

A server that refuses a request because it did not keep the last response ends the run as
`setup_error` at whatever turn, with no verdict, and `error` starts with `The model's server did not
keep its last response`. A 404 after the first turn gives no verdict either. OpenAI keeps its
responses unless your organization has zero data retention. Then use `openai-tool` with a gateway
such as LiteLLM in front of OpenAI, since a gateway gets the whole conversation.

Any other refusal keeps its ending. If a session no longer fits the model's context, for example,
the run is scored as it stands, and [`deepgym screen`](screen.md) prints the server's words. Ollama
does not refuse such a session. It cuts the conversation and says nothing, so give it enough context
(`OLLAMA_CONTEXT_LENGTH`).

DeepGym warns, once for each model, if the server counts fewer input tokens for a request than for
an earlier one of the same run. The model's own output does not count in that, as some servers leave
out earlier reasoning. The warning does not catch every cut. Nor is it a proof, since a server can
count only the tokens that it had not read before, so the scores stay as they are.

## API tool agents

`AnthropicToolAgent` and `OpenAIToolAgent` give the model only the environment's
declared API tools, or [its shell](#in-a-session-with-a-shell) if it declares none, plus a
`done` tool. No hosted or server-side tool (web search, code execution, browsing) is requested,
and provider keys stay on the host. An environment declares its tools as trusted configuration:

```python
from deepgym.models import MultiTurnEnvironment
from deepgym.tools import HttpRoute, HttpTool

env = MultiTurnEnvironment(
    task='your task',
    snapshot='your-app-snapshot',
    root_service_start='your trusted service start command',
    tools=(
        HttpTool(
            name='bugzilla',
            description='Bugzilla 5.0 REST API. Put the API docs the task needs here.',
            base_url='http://127.0.0.1:8080',
            routes=(
                HttpRoute(method='GET', path='/rest/bug'),
                HttpRoute(method='GET', path='/rest/bug/{id}/comment'),
                HttpRoute(method='POST', path='/rest/bug/{id}/comment'),
            ),
            headers={'X-BUGZILLA-API-KEY': app_key},
        ),
    ),
    allowed_actions=frozenset({'tool', 'done'}),
    max_steps=None,
)
```

`base_url` must be on a loopback host. A call names a method and a path that fits a
declared route; `{name}` matches one path segment and `{name:path}` also takes an
encoded `/` (GitLab project paths and file paths). The model supplies only the method,
path, query and JSON body. Each call is a Session `tool` action: the host checks it,
then a constant runner sends it with http.client from inside the sandbox, as the agent
user in the offline network namespace. Its request arrives on stdin from a root-only
file. Redirects are returned, never followed.
Header values are credentials: masked in dumps, environment fingerprints and validation
errors, and every tool's are redacted from every call's record and result, including
forms an app may echo (escaped, percent-encoded, base64, a Basic pair or password, any
letter case) and the cookies it sets. A body that isn't UTF-8 comes back base64-encoded,
with its bytes redacted. Header values must be ASCII, a Basic pair inside one too, so the
bytes an app sees match what redaction looks for. Pattern redaction cannot catch every
transformation, so declare only routes that never return credentials. An environment with tools allows exactly
`tool` and `done`. Tools are trusted configuration, so an inline environment sent to the
sessions API cannot declare any; a registered environment can, in code or in its
folder's `metadata.json` (`tools`, `allowed_actions`, `root_tool_settle`).

A route allows exactly a method and a path; the body is checked only as JSON, not
against the app's operations. A declared GraphQL endpoint (`POST /graphql`) or any
other endpoint that dispatches on its body (a JSON-RPC method, a batch call) therefore
allows every operation the tool's credentials permit. Give such a tool an app account
whose role allows only what the task needs.

The observation, which the model gets back whole, records the full request, the full
response (status, every header, the body) and timing. A response cut short keeps every
byte that arrived, marked `"incomplete": true`, and counts as a failed call. A write
whose response was lost, cut short or stopped by the step timeout is marked
`"uncertain": true` and is never retried.

An app may still change after it answers a write (a queued job, say) or after its runner
was stopped, so the session holds every write it sends as unsettled; only a call that
never connected is cleared. Before the final verifier runs, the environment's trusted
`root_tool_settle` command (root, offline namespace, `setup_timeout`) must settle them:
exit 0 only once the app has applied or abandoned every request it received, for example
by stopping its server or waiting for its queue to drain. Without it, or if it fails,
the episode gets no verdict (`error_type='unsettled_write'`) whatever its score, and
counts toward the masked rate. Writes leave no settled state between steps, so an
environment whose tools have any route other than `GET` cannot have a step verifier.

Only the `done` tool ends the episode; app output that reads `DONE` does not. A reply
without tool calls gets a reminder. Defaults are uncapped: maximum effort, Anthropic's
model-maximum `max_tokens`, no OpenAI output limit, and only the turn, time and USD
limits the caller's `Budget` sets. `AgentResult.messages` holds every model message, full
responses with their usage included, with values that look like credentials redacted, as
in a trace file (see [Credentials in traces](traces.md#credentials-in-traces)). A
provider response that never completed is kept
too, as what arrived marked `"status": "incomplete"`, and its tool calls never run. Nor
do the calls of an Anthropic response that stopped for any reason but tool use: the run
ends, as `token_limit` when the stop was `max_tokens` or `model_context_window_exceeded`,
as `refusal` for a refusal and as `error` for any other, and the response is kept with its
`stop_reason`, usage and `input_json`, each call's input exactly as it streamed. An
Anthropic reply stopped by `max_tokens` with no tool call is asked to continue, so the run
goes on. One stopped by `model_context_window_exceeded` has nothing to continue from, so
it ends the run as `token_limit` with or without a tool call. Under
`dg.trace`, each step also carries the messages that produced it, with the token usage of
the responses among them and, given `prices`, its cost: a reply's on its first action. The
computer agents record messages and usage the same way: each full response, with its
reasoning (Anthropic's summarized thinking) and actions, and each result sent back. A
screenshot sent to the model is left out of the messages, since it is the observation of
the step before. A response
that led to no action, such as a closing answer or one the provider failed, is kept in
the trace's `unattached_messages` when the run ends, with what was sent since the last
action, so the trace holds every message in `AgentResult.messages`. Its usage is recorded
as the trace's unattached usage, as is a CLI agent's run, so the trace's totals match
`AgentResult.usage` and `AgentResult.cost` up to float rounding. A response that reported
no usage is never counted as 0 tokens: the trace's `usage_complete` is false instead,
and its cost total null. So an incomplete CLI run keeps its partial CLI cost in
`AgentResult.cost`, labelled incomplete, while the trace's cost total is null.

### In a session with a shell

An environment that declares no API tools lets its solver work with shell actions. There the
same two agents give the model those that `allowed_actions` has, each call one step of the
session. So does [the Claude Code on your machine](screen.md#the-claude-code-you-already-have) in
`deepgym screen`:

| Tool | Action | What the model gets back |
|---|---|---|
| `bash` | `bash` | The exit code and the whole output |
| `write_file` | `write_file` | The path that was written |
| `python`, if `bash` is not allowed | `code` | The exit code and the whole output |

Each command starts in the work directory, in a new process, and is stopped after
`timeout_per_step` seconds. The model is told so, and gets what a stopped command had printed.
Several calls in one reply run one after the other. A command that fails is a result like any
other. A call that the tools do not take, such as a path outside the work directory, comes back
with the reason, and the calls after it in the same reply do not run.

Only the `done` tool ends the episode here too, so a line `DONE` in one of your files does not.
The final verifier can read what the model said beside that call, or in its last reply without a
call if it said nothing there. With `mode='local'` the commands would run on your own machine with
no sandbox around them, so `deepgym screen` and the UI refuse that.

## CLI isolation and its exposure

For [Harbor CLI sessions](environments/importers.md#harbor-cli-sessions) on E2B, DeepGym
builds a separate template with the supported CLIs. Other sessions need the CLIs
installed in the sandbox image before launch. Harbor CLI sessions require E2B.
Modal supports default Bash submissions only. Its sandbox cannot create the PID
and network namespaces needed for strict mode. Default Harbor tasks can run
as root with public internet. The process isolation
guarantees below apply to [strict Harbor sessions](environments/sessions.md#harbor-sessions).

Where the command line starts the CLI itself, as both agents' do, a CLI that is not in a
folder of the image's PATH that only root can change (a command line that names it by its
path takes that path) is refused before its version is checked (see
[Where the provider key goes](#where-the-provider-key-goes)): with no verdict
on the agent's first action, as a `provider_error`, and graded 0 after an earlier step.
The supervisor that starts the CLI runs on the image's `python3`, for which the same holds as
in [every session](sandboxes.md#per-environment-images): with one that is too old the run ends
before the agent's first action, with no verdict.
The tested releases are in `deepgym.agents.SUPPORTED_CLIS`. Each run checks the
installed version inside the sandbox before launching the task: the tested release or a
later one in its major version (below 1.0, its minor version) runs; anything else is
refused, with an error that names the version the sandbox has, the releases accepted and
the command that installs the tested one in an image.
On the agent's first action, before the CLI starts, that refusal is a `setup_error`, with
no verdict. Once the agent has acted, a version error is graded 0
(`policy_sandbox_failure`), even for a wrong image, since an earlier step may be why the
check failed: so is Codex's failure to read its maximum effort, and a version check that
outruns its 10 s. A check the run's deadline stopped ends the run as `time_budget` either
way. The observed version is retained in result and trace
provenance, but not, for example, when the run fails as `CLI supervision failed: its status
is malformed` or `CLI supervision failed: the host was not asleep`, or has no verdict for a
failure of the supervisor's own setup. Their flags must match the adapters.
The environment must allow `bash` or `cli`, and its backend must retain a separate network
namespace. LocalBackend and provider-only network blocking without that namespace
are refused. GUI-only environments cannot gain shell access via an agent adapter.

Claude Code runs with its full built-in tool set, less WebSearch unless the environment
turns web search on (see below). It starts with `--safe-mode`,
`--setting-sources ''` and `--strict-mcp-config`, so the sandbox's own customizations are
not loaded: no user, project or local settings, none of their hooks, no `CLAUDE.md` files,
no auto-memory and no MCP servers. A managed policy settings file on the machine still
applies. Codex starts with `--ignore-user-config`, which skips only its `config.toml`:
`AGENTS.md` files and skills in the sandbox, the user's and the work folder's, are still
loaded. It also starts with `--dangerously-bypass-approvals-and-sandbox`, since DeepGym's
sandbox holds it: its approval policy is `never`, so it asks nobody, and no second model of
Codex's answers for a person. And it starts with `--disable statsig_gates`: Codex would
otherwise ask an OpenAI host at its start for switches that change what it does, so the same
release could run differently from one day to the next. Its model list, with the instructions
for each model, is the one inside the release. Only with the key in a sandbox that has the
internet, as a Harbor task's can, does Codex get the list from OpenAI instead. And
`--disable plugins` keeps it from downloading OpenAI's plugins from GitHub at its start, about
100 MB into the agent's home wherever the sandbox has the internet. A plugin that your image
turns on in `/etc/codex/config.toml` is off too. That file's MCP servers still load.

Of the variables that the image sets with `ENV`, the CLI itself gets only `PATH`, the language,
`TERM` and `TZ`: an `HTTPS_PROXY`, a `TMPDIR` or a `CLAUDE_CODE_EFFORT_LEVEL` would change how it
works. The commands that it runs get them all, [as any command of the
agent](environments/importers.md#what-the-tests-get-of-the-image). What the run sets itself, such
as `HOME`, keeps the run's value, and an image's `RUST_LOG` doesn't reach Codex's commands. For
this, Claude Code runs its commands in bash, also in an image with zsh. On a Debian image Codex's
commands don't see the image's `PATH`: Codex starts them in a login shell, where `/etc/profile`
sets it anew. If another program starts the CLI, its commands get only what the CLI itself gets and
what that program sets.

Web search is off unless the environment asks for it. Claude Code's WebSearch tool and
Codex's web tool (`web.run`, or `web_search` for some models) are run by the provider, not
in the sandbox, so the network rule below does not stop them, and a search can find an
answer that is on the web: the later fix of a real bug, say. The session therefore starts
Claude Code with `--disallowedTools WebSearch` and Codex with
`--web-search disabled`. `MultiTurnEnvironment.cli_web_search=True` leaves the
tool on for a task that needs the web. It requires `cli_provider_egress` and
allows provider search through the host relay while the sandbox stays offline.
Strict mode rejects this opt-in before allocating a sandbox. Imported Harbor
tasks cannot set `cli_web_search`. The CLI step
records which it was: the switch is on the command line in its action, and its observation
metadata has `web_search`, the environment's setting. The switch needs a command line that
starts the CLI itself, as both agents' do. While web search is off, `Session.run_cli`
refuses a command line whose first word is not a file named `claude` or `codex` (a shell
that wraps the CLI, say) with an `IncompatibleTaskError`: there the switch would land
among the wrapper's arguments. Only that name is checked. Claude Code's WebFetch tool
stays: the CLI fetches the page itself, from inside the sandbox, where the network rule
applies. With a key in the sandbox, a command can still call the provider's
API and request a search. The host relay checks offline requests before signing.

### If the CLI fails after its work

Claude Code exits with code 1 if it could not write all of its own events because the disk was full,
also if there was room again for its last answer. If the last event that DeepGym got says that the run
completed, the run ends as `completed` all the same, and its grade counts. Otherwise an exit code other
than 0 ends the run as `error`, which is scored.

The trace of such a run can lack events, and a part of one can stand in the output as text. It has the
exit code as the step's `exit_code`, and what the CLI said last at the end of the step's
`observation.content`. In the DeepGym UI the code is on the run's **Info** tab, as
**Command exit code**.

### If the run's work fills the disk

Before the CLI starts, DeepGym sets disk room aside for its output and for the status that ends the
run: 64 MB, or a sixteenth of the free space if that is less. So the CLI's last events and its exit
code are kept although the disk is full, and the run is graded. The room is no limit: longer output
goes on past it while the disk has space. A file system or a sandbox Python that can't set room
aside (`fallocate`) runs the CLI without it.

With the host relay, each model call passes through files in the sandbox. Its responses go through a
small memory file system, and its requests too once the disk is full, so the run goes on. It takes at
most a tenth of the sandbox's memory, and half of that for requests. A call that doesn't fit ends the
run as an error. So does every call on a full disk if the sandbox can't mount such a file system, or
if each file for it first goes to its disk, as can be on Daytona when the image's user isn't root.

### Which model answered

The model you request and the model that writes the replies can differ: a provider can
serve another model, and a proxy or a fallback can change it on the way. So a CLI agent
reads the model's name from the CLI's own output and checks it.

- **What is recorded.** `AgentResult.served_models` has the name on each reply, in order
  (`None` for a reply that names none). The trace keeps each name once, in
  `provenance.agent.served_models`. The API agents fill both from each response; only
  the CLI agents check the name.
- **Claude Code** names the model on every assistant message. Messages the CLI writes
  itself (an API error, say) and the replies of subagents it starts are not counted; they
  stay in the step's events.
- **Codex** names no model in its events. It reads the model the provider says answered
  each call (the `openai-model` response header) and compares it with the one requested
  itself. When they match it writes a line to its log, which the session turns on with
  `RUST_LOG` (the model's commands don't get that setting), and the run records that name
  for each call. When they differ it prints a `model rerouted` notice, which the run
  records too. An empty list means the provider named no model and the CLI saw no reroute.
- **What counts as the same model.** The requested id, in any case, or a dated snapshot
  of it: `claude-x-20260101` or `gpt-x-2026-01-01` for `claude-x` or `gpt-x`. A `[1m]`
  at the end of the requested id is ignored. Anything else is another model. That
  includes a CLI's short alias such as `opus`: request the provider's model id.
- **On a mismatch** the run stops at that reply, and the result's `error` and the trace
  say which model was requested and which answered. A run the harness was already
  stopping (a budget ran out, or it hit the output limit) keeps that reason: a reply that
  comes in after the stop does not change it.
- **No verdict only on the agent's first action, before any model output.** Once the
  agent's content is in the conversation, a real swap may be one it set off: the
  provider's safety system can answer
  with another model. And a command line that starts the CLI through a wrapper leaves the
  CLI's process open to the agent's processes, which can make it print a line that names
  any model (see [Where the provider key goes](#where-the-provider-key-goes)). A
  mismatch therefore ends as `model_mismatch`, with no verdict, only when the reply came
  before any model output on the agent's first action in its session. Any other ends as
  `error` and is graded on the state the run reached, with the
  [host relay](#with-the-host-relay) too. That includes a real swap the provider or a
  proxy makes after the model's first output, or on any action after the first. A trace
  without a verdict is left out by `--only-valid` exports.
- **A safety reroute** is named as one. Codex gives the reason `HighRiskCyberActivity`
  when the provider's safety system moved the run to another model. What decides is the
  first model output: any reasoning, message or action. After it, the model's own content
  is in the conversation, so the conversation set the reroute off. The run ends as
  `safety_check`, and the state it reached is scored, as it is after a refusal. Before it,
  the task set the reroute off, and its `error` starts with
  `Task triggers provider safety`, so the gym's owner can find the task and change it. On
  the agent's first action the run then ends as `model_mismatch`, with no verdict; on a
  later one as `error`, scored, as above.
- **A refusal in Claude Code** follows the same rule. The CLI asks the same model once
  more after a refusal, and a run that goes on from there is an ordinary run. A refusal
  that ends the run is named in the CLI's own output: its last message and its `result`
  both have the stop reason `refusal`. After the first model output, which includes
  text of the refused reply itself, the run ends as `refusal`. The state it reached is
  scored, and a screen counts the attempt as 0 with the reason `refusal`. Before it,
  the task itself set the refusal off. The run ends as `provider_error` with no
  verdict, since no other model answered, and its `error` starts with
  `Task triggers provider safety`. Either way `error` has the CLI's refusal text, and
  the step's events have everything the CLI printed. A subagent's refusal is not the
  run's: the main thread goes on.
- **No other model after a refusal.** For some refusals Claude Code would ask another
  model and go on. The runtime starts the CLI with
  `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1`. With it, in the recorded runs, such a
  refusal ends like any other and no other model is asked, by the main thread or by a
  subagent. Should the CLI still ask another model, that model's first reply ends the
  run, as above. It comes after the refused reply, the model's own output, so the run
  ends as `error` and is graded.

```python
import os

from deepgym.agents import CodexAgent
from deepgym.models import MultiTurnEnvironment

env = MultiTurnEnvironment(
    task='your task',
    snapshot=os.environ['DEEPGYM_CLI_SNAPSHOT'],
    cli_provider_egress=True,
    allowed_actions=frozenset({'cli'}),
)
agent = CodexAgent(model='your-codex-model', allow_model_credentials=True)
# OPENAI_API_KEY is read on the host; the CLI receives its CODEX_API_KEY equivalent.
```

`MultiTurnEnvironment.cli_provider_egress=True` is a separate, required opt-in for
CLI transport. By default Daytona blocks all sandbox network traffic; the provider
tunnel cannot reach its upstream API through that outer block. This flag removes
Daytona's sandbox-wide network block so the trusted proxy can connect outward.
**Trusted root processes outside the offline namespace then have unrestricted
egress**, not provider-only or HTTPS-route-limited access. The agent still runs in
its loopback-only network namespace and PID containment; root service startup and
the verifier remain inside the offline network namespace. Missing opt-in is rejected
before CLI launch, as is a task that allows neither `bash` nor `cli`, with an
`IncompatibleTaskError` (`incompatible_task`, no verdict), and inline API environment
specs reject the override.
Use it only on trusted CLI snapshots.

On Modal and E2B the same flag opens less. Without it those sandboxes have no network
at all. With it, `dg.session()` asks the provider to allow only the model API hosts
(`deepgym.cli_runtime.CLI_EGRESS_HOSTS`: `api.anthropic.com` and `api.openai.com`)
and to block everything else, so trusted root processes reach those hosts and nothing
more. Both providers match a host by the TLS server name on port 443, without
decrypting the traffic. E2B also matches the Host header on port 80, and allows all
traffic to its default DNS server, 8.8.8.8. The session then isolates untrusted code as on
Daytona: the agent, root service startup and the verifier run in the loopback-only
namespace, and a sandbox that cannot build that namespace refuses the session. To
allow one provider only, open the sandbox yourself:
`Session(env, SandboxBackend(open_sandbox('e2b', env.image, egress=('api.anthropic.com',))))`.
Docker containers have no network, so CLI agents are refused there: the run raises a
`SandboxError` before a step is recorded, and a CLI agent's episode has no verdict. Apple
containers always have a network. The allowlists are tested against stand-ins for both
SDKs; no Modal sandbox has run a CLI agent yet, and a Claude Code or Codex run on Modal is
refused before the CLI starts (see [Where the provider key goes](#where-the-provider-key-goes)).

`allow_model_credentials=True` explicitly permits the model and its commands to
read the real provider key. A root-owned CONNECT proxy outside the namespace and
a loopback bridge inside it permit only the selected provider hostname on port
443. DNS results must be public addresses; connections use the validated numeric
address. Daytona's privileged loopback toolbox remains outside the agent's
namespace. This is destination filtering, not HTTPS-route filtering or account
spend enforcement: arbitrary calls to that provider can bypass CLI accounting.
The CLI and its children inherit matching `NO_PROXY`/`no_proxy` values for
`localhost` (including its trailing-dot form), `127.0.0.1`, and compressed/expanded
`::1` with or without URL brackets. Local app traffic therefore bypasses the provider
proxy inside the isolated namespace. Other 127/8 addresses and IPv4-mapped IPv6
forms are not explicitly bypassed; remote destinations retain the HTTP(S) proxy.
TLS is opaque to the tunnel, so shared CDN addresses may also serve other hosts;
the CONNECT allowlist is not an application-layer endpoint guarantee.

### Where the provider key goes

By default the CLI makes its own model requests, so its key goes into the sandbox for the
run, as this section describes. With `host_relay=True` on the agent, the key or login stays
on the host and the host forwards the CLI's model calls: see
[With the host relay](#with-the-host-relay) below.

- **One key, in the environment only.** The CLI gets the one key it needs:
  `ANTHROPIC_API_KEY` for Claude Code, `CODEX_API_KEY` for Codex (read from
  `OPENAI_API_KEY` on the host). It is set in the CLI's process environment for that run.
  Whitespace around the key, which an `.env` line often leaves, is not passed on: the
  agent strips it, and a `CliRequest` whose key starts or ends with whitespace is refused.
  Claude Code also gets the workspace header when `ANTHROPIC_WORKSPACE_ID` is set; the id
  must be at least 8 letters, digits, `_` or `-`.
  Nothing else of the host's environment enters the sandbox: not the other provider's
  key, and not the Daytona, E2B or Modal keys that create the sandbox.
- **Not in a command line; carried in by a staged file.** The key is not in the CLI's
  arguments, and a task that contains it is refused when the agent builds the command
  line. That keeps the key off the command line, not out of what already holds the task:
  a session under `dg.trace()` has by then written the task into the first record of its
  trace file. The key travels in a request file in root's staging folder, outside the
  work directory and the agent's home. The supervisor empties that file as soon as it has
  read it, before the CLI starts. On Daytona, when the sandbox's default user is not
  root, the file is first uploaded to a temporary folder of that user, which the agent
  user cannot open; one root command then copies it into the staging folder and deletes
  the first copy. If that command does not run to its end, the first copy stays until the
  sandbox is deleted.
- **Redacted from the run's events, output and supervisor errors.** The key and the
  workspace id become `[REDACTED]` in every CLI event, in the captured output and in
  supervisor errors before the session, the trace or the agent's result sees them, in
  their base64, hex and percent-encoded forms too, and when split over lines or strings.
  A copy split over consecutive events is hidden in the stored events and output when the
  run ends. Values that only look like credentials (known token prefixes, URL passwords,
  private keys) are hidden as well. The reply the final verifier reads has only the key
  and the workspace id redacted (with the host relay, its credentials), so a task can
  be graded on an answer that looks like a credential; the agent's `final_text` and
  `error` and the session's record of the reply hold it redacted against all the run
  printed (see [Credentials in traces](traces.md#credentials-in-traces)). A Claude Code or
  Codex run that fails in the sandbox (its supervision or its cleanup) after replying
  never reaches the final verifier: `score()` returns the result that failure fixed, the
  agent's judged 0 (`policy_sandbox_failure`) or no verdict for a provider or network
  failure (but for a poll the sandbox provider garbled, and one that holds up the polls of
  a run with no deadline for two minutes while the host is awake, as above), whatever the
  reply said. The task in a trace's first
  record is redacted only as every text of a trace is, by what looks like a credential (see
  [Credentials in traces](traces.md#credentials-in-traces)), not by the key itself.
  `CliRequest` leaves its environment out of its dumps and its repr, and the message of a
  refused request does not quote its input. That error's `.errors()` and `.json()` can
  still hold the input, the environment included: call them with `include_input=False`
  if you log or return them.

What this does not cover: the model can read its own environment. A key it prints in a
form redaction does not look for (reversed, base32, encrypted) is not recognized, and a
key it writes into a file of its own stays in that file, where the verifier and a work
directory archive can see it. Give CLI runs a key you can revoke, with a spend limit, and
treat their traces as sensitive: task contents appear in them too. The key is also not
limited to the routes the CLI uses, and there is no live dollar metering.

The CLI runs as `dgagent` with capabilities and privilege escalation disabled.
CLI-capable sessions create a persistent PID namespace before any agent execution,
including setup and desktop processes. Each CLI invocation runs in a nested PID namespace.
PID 1 there is a small program of DeepGym's that runs as root: it starts the CLI as `dgagent`,
collects the processes that have ended, and ends with the CLI. A command of the agent's that
kills the CLI itself, by its name, by its number or with `kill -9 -1`, ends the run, and the work
is graded as it is then.
The CLI runs from a copy of its program that only root can read: Claude Code's binary, or
for Codex the platform binary its npm launcher would hand over to, started directly, with
the variables the launcher sets and its other program copied beside it. Before any of the
CLI runs, its supervisor copies them into a new folder under `/opt` that only root can
write, which is removed after the run: the sandbox needs that much free disk while it runs,
320 MB for Claude Code 2.1.352 and 380 MB for Codex 0.180.0's two programs.
`/usr/bin/env`, which enters the work folder between the drop to `dgagent` and the CLI, is
copied and run the same way. The kernel keeps a process started from a program its user
can't read away from that user's other processes, so no process of the CLI's start is one
they can get into: the CLI's own tools, which run as `dgagent` too, and processes an
earlier step left running can't read or change its memory, read its environment, or write
through the files it holds open, its output among them. That needs the kernel setting
`fs.suid_dumpable` at 0 or 2, as most distributions ship it (`cat /proc/sys/fs/suid_dumpable`
in a sandbox shows it): at 1 the kernel leaves such a process open to its user, so there,
or where the setting can't be read, the run is refused before the CLI starts, as below.
Modal runs its sandboxes on gVisor by default, which doesn't provide the setting, so every
Claude Code and Codex run on Modal is refused that way. The image's own files are not
changed.
The supervisor finds the CLI only in folders of the image's PATH that only root can change
(a command line that names it by its path takes that path), and copies it only if only
root can change it and every folder it is in, the rule the session's setup checks root's
own PATH by; for Codex, so must the parts it links beside
the copy (its bundled search tool, say), with everything in them. If that fails, the CLI
does not start: an install the agent can change could have been changed in an earlier step.
That ends the run with no verdict on the agent's first action, and graded 0 after an
earlier step, like the supervisor's other setup failures. A command line that starts the CLI
through a wrapper is run as given, without this. Teardown kills the
persistent namespace's pinned init through a pidfd and waits for kernel destruction
before verifying that no live agent-UID process remains. The UID scan never serves
as the termination mechanism. Root services and verifiers stay outside containment.
CLI finalization also covers zero-dollar budgets and expired preflight deadlines,
before returning a result for grading. When that teardown fails, nothing is verified.
Before the agent acted, the episode has no verdict. After it acted (a CLI run, or
steps taken before the CLI agent's turn), the episode is the agent's judged 0
(`policy_sandbox_failure`), a timeout included, since its own processes may be why.
It has no verdict only when the sandbox provider or the network failed.
Ordinary GUI scoring does not finalize CLI containment or stop the desktop.
Linux pidfds and util-linux PID/mount namespace support are required; unavailable
containment fails closed. This avoids relying on unverified cgroup delegation.
Root captures stdout outside agent-writable directories. One `cli` Session action
contains its nested events; events are never replayed through `Session.step`. A line of
the CLI's stdout is an event when it is a JSON object nested at most 195 lists and objects
deep (`deepgym.cli_runtime.EVENT_NESTING`), so that a trace holding it reads back from a
store: pydantic reads JSON 200 levels deep, and a trace record puts 5 around an event.
Any other line stays in the output as text. A JSON object nested deeper is not kept as an
event, but it still counts for the run's turns, cost, the models that answered and its
first output: the agent reads it with the parts past that depth cut.
All processes with that episode's agent UID, including detached children, stop
before grading. This also stops an agent-owned browser/desktop: CLI grading must
inspect persisted state or separately owned services, not a live agent browser.
The verifier retains its separate unprivileged identity.

`MultiTurnEnvironment.root_service_start` starts trusted image services as root
inside the offline namespace before files, desktop, and ordinary setup. It uses
`setup_timeout`; the command must fail if readiness fails. Never populate this
field from model output. It supports snapshots whose database/web services need
root startup, without making the agent or verifier root.
Inline API specifications reject nonempty `root_service_start`; trusted registry
environments can retain it.

### With the host relay

`ClaudeCodeAgent(model=..., host_relay=True)` or `CodexAgent(model=..., host_relay=True)`
keeps the model credential on the host. Strict Harbor CLI sessions require
`host_relay=True` and refuse `allow_model_credentials=True`. The session
still needs `cli_provider_egress=True`: a session builds the agent's network namespace only
on a sandbox that has a network, though the relay itself uses no sandbox egress.

```python
from deepgym.agents import ClaudeCodeAgent

agent = ClaudeCodeAgent(model='claude-opus-5-5', host_relay=True)
result = agent.run(session, session.start(), task=task, budget=budget)
```

`deepgym screen` requires `--mode e2b --host-relay` for a Harbor task with a
CLI agent. To run a CLI agent inside the sandbox of another session, choose exactly one of
`--host-relay` and `--allow-model-credentials`. With neither, `claude-code` runs
[on your own machine](screen.md#the-claude-code-you-already-have) and has no tools but the gym's.

```bash
deepgym screen my_task --agent claude-code --model claude-opus-5-5 --mode e2b --host-relay
```

For Claude Code the screen also asks the Anthropic models API for the model's top effort and
output with the host's key, through the same network path. A host with only a login is not
asked: DeepGym sends no request of its own on a login, so Claude Code gets an output limit
above every model's upper limit and clamps it to its upper limit for the model, as the trace
records.

A job sent to `POST /api/jobs` takes `"host_relay": true` in place of
`"allow_model_credentials": true`, but still needs the provider's key in the server's
environment (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`). The relay then forwards with what
the host's CLI would use (see below): for Claude Code a key in its environment wins over a
login, so a job runs on a key unless Claude Code's user settings `env` clears it. A login
works through `deepgym screen --host-relay` and the agents' `host_relay=True`.
For Harbor CLI jobs the dialog always uses the relay and the API requires
`"host_relay": true`. It rejects `"allow_model_credentials": true` with HTTP 400.
For other CLI jobs the dialog asks for the key opt-in and the API accepts either.

For an offline agent the host checks each request before signing it. It accepts
the CLIs' `function`, `custom`, `namespace` and `tool_search` tools, plus
custom tools without a type. Codex uses namespaces to group tools and
`tool_search` to find deferred tools. Provider `web_search*` requires the
environment's `cli_web_search` opt-in. Strict mode always blocks web search.

Any other provider tool type gets HTTP 403 naming the type until the relay
explicitly supports it. This includes `mcp`, `web_fetch_*`, `code_interpreter`,
`shell` and `image_generation`, even with an existing container or an inline
mask. The rule applies to tool choices, nested tools, Responses input items
and tools added in messages or compaction. Anthropic selection modes such as
`auto` choose among declared tools. The relay checks each entry in OpenAI's
`allowed_tools` list. It also refuses `mcp_servers` and affirmative MCP
approvals.

Even with search enabled, a string in a field named `url` or ending in
`_url` or `_uri` must start with `data:`. This includes URLs in results,
citations and media inputs. The relay also refuses sources of type `url`.
It skips provider-written `output_text.annotations`, parameter schemas and
model-written tool inputs, arguments, actions and patch operations.
Ordinary text and file IDs can still pass. Offline requests must be readable
JSON objects with unique keys.

- **What the host uses** is what its own CLI would use, read when the run starts.
  - Claude Code: its environment, with the `env` of its user settings
    (`~/.claude/settings.json`, or `settings.json` in `$CLAUDE_CONFIG_DIR`) over it, as
    Claude Code applies them. The credential is `ANTHROPIC_AUTH_TOKEN` and
    `ANTHROPIC_API_KEY` (both when both are set, as Claude Code sends both), else an
    `apiKeyHelper` (refused: the relay does not run it), else `CLAUDE_CODE_OAUTH_TOKEN`, else
    the login the host's `claude` keeps. That is `.credentials.json` in its config folder, or
    on macOS the login keychain item Claude Code 2.1.337 names: account `$USER` (or
    `claude-code-user` when that name has other characters than letters, digits, `.`, `_` and
    `-`), service `Claude Code-credentials`, with a dash and the first 8 hex digits of the
    SHA-256 of `$CLAUDE_CONFIG_DIR` after it when that is set (`CLAUDE_SECURESTORAGE_CONFIG_DIR`,
    when set, takes its place there, and an empty one means no suffix). A login Claude Code
    has spread over more than one keychain item, which it does when it outgrows one, is read
    from the first item only, and refused when that does not hold it. The endpoint is
    `ANTHROPIC_BASE_URL`, else the Anthropic API. A stored login that has expired when the run
    starts is refused: run `claude` on the host to refresh it. So is a Claude Code that signs
    its calls in a way the relay cannot carry: `ANTHROPIC_CUSTOM_HEADERS`, or a cloud
    provider (Bedrock, Vertex, Foundry).
  - Codex: the model provider its `config.toml` names (`$CODEX_HOME`, else `~/.codex`): its
    `model_provider`. A legacy top-level `profile` key is refused, as Codex 0.172 refuses
    it. A provider or profile chosen on the host's command line (`-c model_provider=...`,
    `--profile`) is not seen: put it in `config.toml`. For the
    built-in OpenAI provider, the key is `CODEX_API_KEY`, `OPENAI_API_KEY` or the key in its
    `auth.json`, in that order, and the endpoint is `openai_base_url`, else the OpenAI API.
    For a provider defined in `config.toml`, the endpoint is its `base_url`, and the
    credential is the variable its `env_key` names, its `experimental_bearer_token`, or with
    `requires_openai_auth` the OpenAI key above; a provider with none signs its calls itself
    (a local server, say). A provider with settings the relay cannot carry (`http_headers`,
    `env_http_headers`, `query_params` and others that may hold a credential or call other
    endpoints) is refused, as is one whose `wire_api` is not `responses`.
  - `api_key` on the agent, when given, is the key in place of the host's. A Codex provider
    that signs its calls itself takes none, and refuses one.
  - The proxy (`HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, each in either case, and `NO_PROXY`)
    comes from that same environment, Claude Code's settings included, and so do the
    certificate files of a TLS proxy, trusted next to the public certificate authorities:
    `SSL_CERT_FILE` and `NODE_EXTRA_CA_CERTS` for Claude Code, `CODEX_CA_CERTIFICATE`, else
    `SSL_CERT_FILE`, for Codex. A file that cannot be read fails the run before it starts.
  - A base URL with a user, a password or a query in it is refused, as one that can hold a
    credential.
- **When the credential changes.** The CLIs refresh their own login when it expires, and
  retry a call the model API refused (401) with the new one. The relay does the same with
  the host's: once a stored login has expired, it reads it again before the next call, and
  after a 401 it reads the credential again where it found it and, when that gives another
  one, sends the request once more with it. Reading again never runs the host's `claude`: it
  takes what the host's own CLI wrote when it last refreshed. When nothing has refreshed it,
  the 401 reaches the CLI as it came. A credential that changed its kind (a key where a login
  was) or its endpoint is not taken mid run, and is logged.
- **What the sandbox gets.** A dummy credential of the same kind, `deepgym-host-relay`,
  so the CLI starts and words its requests as the host's CLI would, and an endpoint on
  loopback in the agent's network namespace: `ANTHROPIC_BASE_URL` for Claude Code,
  `--config` options for Codex (its `openai_base_url`, or a copy of the provider without
  its credential, whose `env_key` is `DEEPGYM_RELAY_KEY`). The endpoint has no path: the
  host adds the path of its own base URL to each request. Its port is the one the
  sandbox's bridge bound when the CLI started, so no process can take it first; the trace
  records the command line with `@DEEPGYM_RELAY_PORT@` in its place. The CLI's command line,
  its environment and the files staged for it hold no host credential.
- **Requests stay as the CLI sent them.** The host puts its credential in place of the
  dummy's and sends the rest upstream as it came: only the auth headers and the hop headers
  (Host, Connection, Content-Length, Transfer-Encoding) change. No header is added, and the
  User-Agent is never changed. The response goes back as it arrives, a stream included, as
  the model API sent it (an encoded body stays encoded), with no timeout of the relay's own
  and nothing cut. Each write to the sandbox carries all that came in while the last one was
  on its way, so a stream of small events is not slowed to one write per event.
- **Only the model API.** The relay forwards `POST` requests to the model API paths alone:
  `/v1/messages` and `/v1/messages/count_tokens` for Claude Code, `/responses` and
  `/responses/compact` for Codex. Anything else is answered `403` in the sandbox and logged
  on the host, and the host checks the method, the path and the size again before it sends
  anything, so the sandbox reaches nothing else through it. Claude Code's own connectivity
  check (`HEAD /api/hello`) is refused that way and the CLI goes on without it. Codex on its
  built-in provider tries a WebSocket first; that is refused too, and the CLI falls back to
  its HTTP transport on its own, a few seconds into its first turn. A malformed request is
  answered `400` (a `Content-Length` with more digits than Python reads included), a body
  with no `Content-Length` `411`, a request head over 1 MiB `431`, one whose next bytes take
  more than 15 seconds to come `408`, and a body over the size the model API documents
  `413`: 128 MB for Anthropic's Messages and Token Counting, 512 MB per request for OpenAI's
  Responses (read as MiB). Each refusal is logged on the host, those that come while the run
  winds down included.
- **The host starts every exchange.** The sandbox never connects out. The polls the host
  already makes for the CLI's output also claim waiting requests; each forward reads its own
  request, and writes the response back through the sandbox provider's own file calls as it
  arrives. So it works behind NAT. A request no longer takes room in the sandbox once the
  host has it. At most 64 requests are forwarded at once, holding at most twice the model
  API's size limit between them. Each agent a CLI runs, its subagents included, has one call
  in flight at a time, so a CLI does not come near that; past it, others wait in the sandbox
  until one ends, the host logs it, and the run's step records `relay_full` in its metadata,
  so the trace shows it. A CLI that hangs up, while its response streams or while it waits
  for it, stops that response: the host closes its connection to the model API, frees the
  request's place and deletes what it left in the sandbox. A run that ends closes the
  connections of all its requests at once. It was run live on E2B. Daytona, Modal and Apple
  containers use the same calls and have not been run with it.

  Each open call needs two files on the host. The `deepgym` command raises its own limit for
  that. A Python program that runs many attempts at once should do so itself: run
  `ulimit -n 4096` in the shell that starts it, or call `allow_many_open_files()` from
  `deepgym.open_files` first. Otherwise its log says `Too many open files`, calls come back
  as `502`, and attempts can score 0.
- **Verdicts.** A relayed request never decides the run's verdict by itself: the agent can
  send requests of its own to the same endpoint. One the host cannot get to the model API
  (no connection, or no answer) is answered `502` and logged, and a response the model API
  breaks off breaks off for its caller, and is logged. The CLI handles either as it would
  its own failed call, and the rules above read its events as without the relay: a CLI that
  gives up on a `502` ends as a provider failure, with no verdict. A request the relay
  refuses or cannot send is answered, as above, and the run goes on. An upstream error (a
  `429`, say) reaches the CLI as it came. A failure on the relay's side of the sandbox ends
  the run instead: a request the host cannot read out of the sandbox, a response frame it
  cannot write there, or a request the sandbox cannot hold (see [If the run's work fills the
  disk](#if-the-runs-work-fills-the-disk)). Each call
  the relay makes in the sandbox (its part of a poll, reading a request, writing a frame)
  does the same when it runs twice, so one the sandbox provider lost in transport is first
  sent again, for up to 60 seconds, since a provider's call drops now and then; when that
  runs out, the run's error names the cause and the 60 seconds.
  That is the agent's judged 0, since its own processes may be why, as when they make the
  CLI supervisor fail in key mode; it has no verdict only when the sandbox provider's
  transport failed, or when the sandbox cannot hold the CLI's first model call before any
  went out, on the policy's first action in its session. A failure of the CLI supervisor's
  own setup before the CLI starts (its bridge cannot listen, or it cannot run the CLI from a
  protected copy: see [Where the provider key goes](#where-the-provider-key-goes)) has no
  verdict only when the run is the policy's first action in its session, since nothing it
  did can be why; once the policy has acted, or for any other failure (a process that
  cannot start, say), it is the agent's judged 0.
- **Cost.** A login has no per-token price: on a Claude Code login, or a Codex provider that
  signs its calls itself, the run's USD cost is unknown, and its provenance says why. The
  price the CLI prints for such a run is a list price, not what the login pays, and is not
  used. A finite `max_cost_usd` is refused there. With a key the cost is reported as before.
- **The model that answered** is read from the CLI's own output, as described above: the
  relay leaves the stream as it came, and a reply from another model gets no verdict only
  on the agent's first action, before any model output, as without the relay. What the
  relay sees of a swap can't show more: the agent can call the relay's endpoint as the
  CLI does, and the relay can't tell those calls apart, nor a swap that the agent's
  content set off from one a proxy made.

What the relay does not cover:

- If a request names an existing hosted container or another provider resource
  by ID, that resource uses its own network settings, which the relay cannot see.
- The agent can still make model calls through it, on the host's account, to the model API
  paths, and choose their query string and headers other than the credential's. It cannot
  take the credential out of the sandbox.
- With public internet the relay permits provider web tools, MCP and URL
  inputs. A provider can fetch public content on the agent's behalf. A direct
  key connection uses a TLS tunnel whose contents the host cannot check, even
  for a sandbox without public internet. Only trusted Python callers should
  opt into that mode for Harbor.
- As in key mode, the agent can spend the host account's rate limits: calls it makes in a
  loop can drive the host's login or key into `429`s, which the host's own CLI then meets
  too. So does the run's own CLI, which then ends as a provider failure with no verdict, as
  in key mode.
- A host proxy that fails answers each call the relay forwards through it with a `502`,
  even with fewer than 64 calls in flight; the CLI handles them as above.
- A Codex signed in with its ChatGPT login is refused: in that mode the CLI also calls
  ChatGPT account endpoints before a turn, which the relay does not forward. Give the host
  an OpenAI API key, or a model provider of its own in `config.toml`.
- Docker containers have no network, so they have no agent network namespace, and CLI
  agents are refused there as before, with the relay too.

## Upgrading the CLIs

`deepgym.agents.SUPPORTED_CLIS` is the sole source of supported versions and npm
package names. The tested release is the oldest supported one; later compatible releases
run too. Image builders can generate the installation command for the tested releases
without maintaining their own pins:

```python
from deepgym.agents import SUPPORTED_CLIS, cli_install_command

print(cli_install_command())  # npm install -g, both tested releases
print({name: release.version for name, release in SUPPORTED_CLIS.items()})
```

Claude Code's package puts its program in place with an install script, which npm 12 runs only
when told to. So the command has `--allow-scripts=@anthropic-ai/claude-code`; an older npm
ignores the option or warns that it does not know it.

DeepGym names no E2B template by default. Build one from the repo's definition with
`python scripts/build_e2b_cli_template.py NAME` (Node 22, Python 3, the sqlite3 CLI,
util-linux and both CLIs at the tested releases), then pass NAME as the environment's
`image`. Give each build a new name, so a recording still names the template it ran on.
`deepgym-cli-agents-20261202`, the template the 2026-12-03 recordings ran on, has no sqlite3
CLI: for a task that needs one, build a new template from this definition.

To upgrade, change the version in that mapping, record sanitized stream fixtures
under `tests/agents/fixtures/<command>/<version>/stream.jsonl` with capture
provenance, run `python -m pytest tests/agents -q` with the new release installed,
then rebuild sandbox images using `cli_install_command()`. The compatibility test
checks the installed CLI's version and every flag supplied by the adapter against
its help. `test_cli_codex_request.py` starts the installed Codex as a sandbox does, with a
stand-in for its model, and reads what it asks for. Both skip a CLI absent locally and never
invoke a model. `DEEPGYM_LIVE_PROVIDERS=docker python -m pytest tests/test_old_systems_live.py`
also installs the new release on Ubuntu 22.04, whose Node is too old for npm to do it. The stream
fixtures of the two pinned releases are sanitized recordings of one completed run
each, made with a stand-in for the provider and no model, with a provenance note beside
them; the other samples are schema-derived, as
their README says. Recording model runs requires separate authorization. Versioned
parser fixtures catch missing upgrade coverage, and a recording is evidence for the
one release and the one kind of run it was made from.

## Offline verification and live smoke

The offline suite covers mappings, provider loops, event streams, budgets,
namespace and identity invariants, capture/ATIF/Parquet preservation, and startup
ordering. The two versioned stream fixtures are recordings; the other stream samples
are schema-derived.
No performance improvement or live sandbox isolation proof is claimed by those
tests. The opt-in GUI test runs on the iTop 3.3 desktop snapshot named in
`DEEPGYM_GUI_SNAPSHOT`, whose root service starts from `/opt/probe/start.sh`: it creates a
uniquely named organization through the GUI and verifies that organization through iTop's API.

With `DAYTONA_API_KEY`, `ANTHROPIC_API_KEY`, `ITOP_ADMIN_PASSWORD`, and `DEEPGYM_GUI_SNAPSHOT` exported, run
from the package directory:

```bash
DEEPGYM_LIVE_AGENTS=1 DEEPGYM_AGENT_MODEL=claude-opus-5-5 python -m pytest tests/agents/test_live.py::test_anthropic_itop_snapshot -q -s
```

The CLI smoke is independently gated by `DEEPGYM_LIVE_CLI_AGENTS=1`. It runs on
Daytona, E2B or Modal, though a run on Modal is refused before the CLI starts (see
[Where the provider key goes](#where-the-provider-key-goes)). Set `DEEPGYM_CLI_SNAPSHOT`
to your trusted Daytona snapshot, `DEEPGYM_CLI_TEMPLATE` to your trusted E2B template, or
`DEEPGYM_CLI_MODAL_IMAGE` to a trusted registry image for Modal, with the supported CLIs
already installed. A case whose
variables are not all set is skipped, and the skip names each one missing. A Modal case is
also skipped, with the reason, where the installed modal is older than 1.7, as on Python
3.10: an older modal cannot let the CLI reach its model provider. It creates a unique file
through the model's tools, then verifies its exact contents after process teardown; no
iTop credentials are needed. The test explicitly enables `cli_provider_egress` and
model-readable credentials. With the sandbox provider's key (`DAYTONA_API_KEY`,
`E2B_API_KEY`, or `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`) and the corresponding model
provider key exported, run any of these (for Modal, the same with `[modal-anthropic]` or
`[modal-openai]`):

```bash
DEEPGYM_LIVE_CLI_AGENTS=1 DEEPGYM_CLI_SNAPSHOT="$YOUR_CLI_SNAPSHOT" DEEPGYM_CLAUDE_MODEL="$YOUR_CLAUDE_MODEL" python -m pytest 'tests/agents/test_live.py::test_cli_snapshot_roundtrip[daytona-anthropic]' -q -s
DEEPGYM_LIVE_CLI_AGENTS=1 DEEPGYM_CLI_SNAPSHOT="$YOUR_CLI_SNAPSHOT" DEEPGYM_CODEX_MODEL="$YOUR_CODEX_MODEL" python -m pytest 'tests/agents/test_live.py::test_cli_snapshot_roundtrip[daytona-openai]' -q -s
DEEPGYM_LIVE_CLI_AGENTS=1 DEEPGYM_CLI_TEMPLATE="$YOUR_CLI_TEMPLATE" DEEPGYM_CLAUDE_MODEL="$YOUR_CLAUDE_MODEL" python -m pytest 'tests/agents/test_live.py::test_cli_snapshot_roundtrip[e2b-anthropic]' -q -s
DEEPGYM_LIVE_CLI_AGENTS=1 DEEPGYM_CLI_TEMPLATE="$YOUR_CLI_TEMPLATE" DEEPGYM_CODEX_MODEL="$YOUR_CODEX_MODEL" python -m pytest 'tests/agents/test_live.py::test_cli_snapshot_roundtrip[e2b-openai]' -q -s
```

Each case skips unless its own snapshot or template, model, provider key, and
sandbox key are present. These commands create paid model calls and Daytona, E2B or
Modal sandboxes when enabled.
