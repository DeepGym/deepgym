# API server

This page covers `deepgym serve`, the HTTP API for scoring from any language: starting it,
authentication, the endpoints, what it answers when a run gets no verdict, and the limits it
enforces.

## Start it

```bash
pip install "deepgym[server]"
```

A development server:

```bash
DEEPGYM_NO_AUTH=true deepgym serve --host 127.0.0.1 --port 8000 --allow-local-exec
```

A production server. With `DAYTONA_API_KEY` set it runs answers on Daytona, which needs
`pip install "deepgym[server,daytona]"`:

```bash
DEEPGYM_API_KEY=your-key DAYTONA_API_KEY=your-key deepgym serve --host 0.0.0.0 --port 8000
```

- The server won't start without auth configured: set `DEEPGYM_API_KEY` for production,
  or `DEEPGYM_NO_AUTH=true` (or `--no-auth`) for local development. Clients send the key
  in the `X-API-Key` header.
- It runs code on Daytona when `DAYTONA_API_KEY` is set; a Daytona that fails to start is
  fatal rather than a silent fall back. Without a key it runs code on the host, so it needs
  `--allow-local-exec` (or `DEEPGYM_ALLOW_LOCAL_EXEC=true`).
- `--host` defaults to `127.0.0.1`; bind `0.0.0.0` to serve other machines.
- **As a systemd service, set `KillMode=mixed` in its unit.** `systemctl stop` then sends SIGTERM to
  the server alone, and it still answers the requests at work, with their true scores, if
  `TimeoutStopSec` gives it the time. By default the signal goes to every process of the unit, so
  also to the judges at work: their runs get no score, and the server answers them with 502.
- `GET /health` needs no key. Interactive docs are at `/docs` and the OpenAPI schema at
  `/openapi.json`.

From Python, `AsyncDeepGym(api_url='http://host:8000', api_key=...)` sends each run to
the server as one `POST /v1/run`. Its `run_batch` and `eval` fan out on the client, one
request per output; they don't call `/v1/run/batch` or `/v1/eval`. If the server answers a run with
422, 502 or 504, the client raises `VerifierError`, `SandboxError` or `TimeoutError` with the reason,
as it does without a server.

## Endpoints

| Endpoint | What it does |
|---|---|
| `GET /health` | Status, package version and `leaked_sandboxes` |
| `GET /v1/capabilities` | What this server supports |
| `POST /v1/run` | Score one output against an inline environment |
| `POST /v1/run/batch` | Score many outputs against one environment |
| `POST /v1/eval` | Score outputs against a suite |
| `POST /v1/environments`, `GET /v1/environments`, `GET /v1/environments/{id}` | Register and list environments |
| `POST /v1/environments/{id}/run` | Score one output against a registered environment |
| `POST /v1/audit/verifier`, `POST /v1/environments/{id}/audit` | Audit a verifier for reward hacking; the model attack runs only when `strategies` names `llm_attack` |
| `POST /v1/benchmarks/audit` | Audit a benchmark for split leakage |
| `POST /v1/jobs/run`, `POST /v1/jobs/batch` | Queue a run or a batch; returns a job id |
| `GET /v1/jobs/{id}`, `POST /v1/jobs/{id}/cancel` | Poll or cancel a job |
| `POST /v1/sessions` and `/v1/sessions/{id}/step`, `/score`, `DELETE /v1/sessions/{id}` | Live multi-turn sessions; see [sessions](environments/sessions.md) |

Registering an environment takes the same fields as an inline run. An invalid environment
is a 422 before anything is queued. Environments sent to the run, batch, job and
environment endpoints have no `image` or `snapshot` field, and one sent anyway is
dropped. A session request whose inline environment sets an `image` or a `snapshot`
gets 422.

A request that fails validation gets 422 with a list of errors under `detail`, each with a
`type`, a `loc`, a `msg` and the refused `input`. The errors come without `input` when it
can't be written as JSON: it holds `NaN` or an infinity (`1e400` reads as one), it is
nested too deep, or the body was not sent as JSON and is not UTF-8 text.

## When a run gets no verdict

**Look at `has_verdict` before you use a `score`.** It stands beside every score, whether of a single
run, a batch, a job or a session. If it is `false`, nothing was judged, and the `score` of 0 is no
grade. Leave such a run out, and don't train on it. Here the verifier had a bug:

```json
{
  "score": 0.0,
  "passed": false,
  "has_verdict": false,
  "error_type": "runtime_error",
  "output": "Verifier error: RuntimeError: a bug"
}
```

Not every run without a verdict gets that far. `POST /v1/run` and `POST /v1/environments/{id}/run`
answer with one of these:

| Answer | What happened | Where the reason is | Try again? |
|---|---|---|---|
| 200 with `has_verdict` false | The verifier ended with an error of its own | `error_type` and `output` | No, repair the verifier |
| 422 with a text in `detail` | The verifier gave no result, or a score outside 0 to 1 | `detail` | No, repair the verifier |
| 502 | The sandbox failed, or somebody stopped the server | `detail` | Yes |
| 504 | The verifier did not end in time | `detail` | Once, as the machine may have been busy |
| 500 | The server itself failed | The server's log. The body can be plain text | Once you have seen the log |

**Let your client wait long enough.** A run may last three times its `timeout`, or 10 seconds more than
it if that is longer, and then a few seconds to end. The start of a sandbox comes on top
([time limits](authoring/verifiers.md#time-limits)). The
Python client waits 120 s for a run with the default `timeout`. One that gives up earlier never sees
the 504.

- **A batch** answers 200, and each of its `results` has its own `has_verdict`. Its `avg_score` counts
  a run without a verdict as 0, and its `judged_mean_score` leaves such runs out.
- **A job** that is `completed` has run, and no more. Look at `has_verdict` in its `result` too. It is
  `failed`, with the reason in `error`, where a single run answers 422, 500, 502 or 504.
- **A session** answers 422 if its verifier does not end, and 504 if its setup does not.
- **A proxy** in front of the server can answer 502 and 504 too, mostly without a `detail`.

## Limits

- Request bodies over 32 MiB get 413: before they are read when `Content-Length` says so,
  else once the first 32 MiB have been read.
- All requests and jobs share one limit of 100 concurrent runs, so `max_parallel` in a
  request splits the server's slots and never adds to them.
- Jobs are `queued` until a job thread is free, then `running`. They count against the
  job limit only while queued or running, and their request bodies may take at most
  256 MiB in all (429 above).
- Finished jobs stay readable up to the newest 10,000 or 256 MiB of results.
- A cancelled job stays cancelled: a queued one is dropped, a cancelled batch starts none
  of its remaining outputs, and runs already going finish within their timeout with their
  results dropped.
- At most 100 sessions run at once; idle ones close after 30 minutes, and the server
  tries to close every session on shutdown.
