# Developer docs

How loopguard works, module by module, for anyone changing the code. For what it does for users, see [README.md](README.md).

Plain Python, standard library only, Python 3.9 or newer. No dependencies to install, nothing to build. The whole program is one proxy process: it listens where your agent points, forwards to your engine, and steps in when a reply loops.

## The repo

```
loopguard.py        CLI: serve / start / stop / fix / status / set
lg/__init__.py      __version__
lg/config.py        the settings schema, validation, env vars, config file
lg/detect.py        loop detection: pure functions, no I/O
lg/pipeline.py      the repairs: inline, distill, restore, agreement check
lg/upstream.py      one streaming request to an OpenAI-style engine
lg/server.py        the HTTP server: chat guard, control API, passthrough
lg/ui.html          the settings page, self-contained (inline CSS/JS)
tests/fake_engine.py    a model server that misbehaves on purpose
tests/test_loopguard.py the whole test suite
Dockerfile, compose.yaml, .dockerignore
qwen-command/loopfix.md  the /loopfix command
```

## UML diagrams

Mermaid, so they render inline on GitHub and most Markdown viewers.

### Component diagram

What talks to what. Only `lg/server.py` touches the network; `detect` and `pipeline` are pure logic over dicts.

```mermaid
flowchart LR
    Agent["coding agent<br/>(Qwen Code etc.)"]
    subgraph LG ["loopguard :8099"]
        S["lg/server.py<br/>Handler + App + Out"]
        P["lg/pipeline.py<br/>Recovery, Memory"]
        D["lg/detect.py<br/>pure detectors"]
        U["lg/upstream.py<br/>ChatStream, Reply"]
        C["lg/config.py<br/>schema + Config"]
        UI["lg/ui.html<br/>settings page"]
    end
    Engine["engine<br/>Strata / Basalt / llama.cpp :8080"]
    Agent -- "POST /v1/chat/completions" --> S
    Agent -- "GET /loopguard/" --> S
    S --> P
    S --> D
    P --> U
    U --> Engine
    S -. "everything else" .-> Engine
    C --> S
    C --> P
    UI --> S
```

### Class diagram

The main objects and who owns whom. `App` and `Memory` are the shared state; everything else is per-request.

```mermaid
classDiagram
    direction LR
    class Handler {
        +app: App
        +handle_any()
        +chat()
        +control(path)
        +passthrough(body)
    }
    class App {
        +config: Config
        +memory: Memory
        +active: dict
        +armed: bool
        +events: deque
        +record(event, o)
        +fix_now()
        +status()
    }
    class Out {
        +write(data)
        +event(chunk)
        +delta(delta)
        +forward(chunk, reply)
        +send(reply, prompt_tokens)
        +error(status, message)
    }
    class Config {
        +path: Path
        +values: dict
        +snapshot() dict
        +update(changes) dict
        +save()
        +public() dict
    }
    class Memory {
        +cuts: deque
        +patches: OrderedDict
        +briefs: deque
        +patch(old, new)
        +clean(messages, o) list
    }
    class Recovery {
        +o: dict
        +messages: list
        +steps: list
        +culprit: dict
        +run() tuple
        +inline(step) Reply
        +distill(step) Reply
        +restore(step) Reply
        +verify(reply) tuple
    }
    class ChatStream {
        +idle: float
        +tick
        +iterate() chunks
        +close()
    }
    class Reply {
        +content: str
        +reasoning: str
        +calls: dict
        +finish
        +usage
        +loop
        +add(chunk) pieces
        +message() dict
    }
    class StreamDetector {
        +o: dict
        +feed(where, piece, index) Loop
    }
    class Loop {
        +kind: str
        +where: str
        +repeats: int
        +start: int
        +describe() str
    }
    Handler --> App
    Handler ..> Out : creates per request
    App *-- Memory
    App --> Config
    Recovery --> Memory
    Recovery ..> ChatStream : _call / ask / generate
    Recovery ..> Reply
    Recovery ..> Loop
    StreamDetector ..> Loop : returns
```

### Sequence diagram

One chat request, both paths: a loop found before sending, and a loop caught mid-stream.

```mermaid
sequenceDiagram
    autonumber
    actor Agent
    participant Handler
    participant Memory
    participant Recovery
    participant Engine
    Agent->>Handler: POST /v1/chat/completions
    Handler->>Memory: clean(messages)
    Memory-->>Handler: cleaned messages
    Handler->>Handler: loop_before_sending
    alt loop before sending, or Fix now pressed
        Handler->>Recovery: run()
        loop strategy.order
            Recovery->>Engine: fix call (nudge, brief, or probe)
            Engine-->>Recovery: reply chunks
            Recovery->>Engine: verify (replay old context)
            Engine-->>Recovery: agree verdict
        end
        Recovery-->>Handler: best Reply
        Handler-->>Agent: repaired reply
    else no loop yet
        Handler->>Engine: stream request
        loop every delta
            Handler->>Handler: StreamDetector.feed
        end
        alt reply loops mid-stream
            Handler->>Recovery: run(partial)
            Recovery-->>Handler: fixed Reply
            Handler-->>Agent: cut text + notice + new reply
        else clean reply
            Handler-->>Agent: streamed chunks
        end
    end
```

### State diagram

The phases an active request goes through (`App.active`, what the status page shows).

```mermaid
stateDiagram-v2
    [*] --> checking : request accepted
    checking --> streaming : no loop before sending
    checking --> fixing : loop found, or Fix now armed
    streaming --> fixing : live loop, or CutNow
    streaming --> done : reply ends clean
    fixing --> done : a fix succeeded
    fixing --> done : all fixes failed, on_failure=partial
    done --> [*]
```

### Activity diagram

One fix run (`Recovery.run`), simplified: the order walk, the failure checks, and the agreement check's three outcomes.

```mermaid
flowchart TD
    Start([loop found]) --> Order["walk strategy.order"]
    Order --> Enabled{fix enabled and applicable?}
    Enabled -- no --> Order
    Enabled -- yes --> Try["run the fix"]
    Try --> Good{reply loops, empty, or same call?}
    Good -- yes --> Fail["Failed: try the next fix"]
    Fail --> Order
    Good -- no --> Verify{verify.enabled?}
    Verify -- yes --> Ask["ask the model: is this what you meant?"]
    Ask --> Agrees{agrees and score >= min_score?}
    Agrees -- yes --> Send["send this reply"]
    Agrees -- no --> Next{verify.on_disagree}
    Next -- next --> Order
    Next -- send --> Send
    Next -- error --> Err([error to client])
    Verify -- no --> Send
    Order -- no fix left --> GiveUp{output.on_failure}
    GiveUp -- partial --> Cut["send the cut text, or GAVE_UP"]
    GiveUp -- error --> Err
```

## The request flow

A chat request goes through five stages. Everything else (models list, embed, anything not `/chat/completions`) is passed straight through by `Handler.passthrough`.

```
agent POST /v1/chat/completions
  |
  1. parse, merge request.extra_body, strip the [[loopfix]] marker
  |    passthrough if: trigger.enabled off, n > 1, logprobs set, or bad JSON
  2. clean the conversation (Memory.clean):
  |    cut old cut-loops, apply remembered text patches, trim repeated
  |    short lines from old thinking, collapse finished repeated rounds,
  |    swap in a remembered brief
  3. check for a loop before sending (loop_before_sending):
  |    manual (marker or Fix now), history_loop, or trigger.context_chars
  |    -> fix now, send the repaired reply, done
  4. stream from the engine, feeding StreamDetector on every delta
  |    live loop -> stop reading, go to 5
  5. fix (Recovery.run): inline, distill, restore in strategy.order,
  |    each checked by the agreement check (verify)
  |    -> send the best reply, or the cut text / an error if all failed
```

Streaming details that matter when you touch the code:

- The reply is written to the client as manually chunked HTTP (`Out.write`), with keep-alive empty deltas every `server.keepalive_s` so the agent does not time out while the engine reads a long prompt.
- Tool-call chunks are held back until the reply ends (`Out.forward`), so a looping tool call can be dropped before the client sees it.
- A `finish_reason` of `stop` on a reply that has tool calls is corrected to `tool_calls` (`inline.repair_finish_reason`).
- If the engine ignores `max_tokens`, the proxy hangs up when the reply passes `max_tokens * chars_per_token * 1.25` (`Recovery._call`).
- When a fix replaces a streamed reply, the cut text is remembered in `Memory.cuts` so the agent sending it back does not re-trigger the loop.

## Modules

### loopguard.py

The CLI. `serve` runs the server in this window (and traps SIGTERM for Docker). `start`/`stop`/`fix`/`status` talk to a running server over the control API at `/loopguard/api/*` with the `X-Loopguard-Key` header. `set KEY VALUE` validates against the same schema the page uses (`FIELDS`).

### lg/config.py

`SECTIONS` is the single source of truth: the settings page, the config file, the CLI `set` command and the env-var names are all generated from it. Each field carries its type, default, label, help, and min/max. Adding a setting means adding one `_s(...)` line here and nothing else.

- `check()` validates and coerces one value; it also holds the cross-field rules (`strategy.order` names, URL prefixes, marker length).
- `from_environment()` reads `LOOPGUARD_<SECTION>_<NAME>` vars; these win over the file and the page, and the page shows the field as read-only (`fixed`).
- `Config.snapshot()` returns the values for one request and re-reads the file when its mtime changes, so hand edits are picked up without a restart. A broken file changes nothing and is reported in `problems`.
- `Config.save()` writes atomically (tmp + `os.replace`, mode 0600, it may hold API keys). Secrets are shown as `********` by `public()` and a masked value sent back is ignored by `update()`.
- `section(values, "detect")` returns `{"min_repeats": 4, ...}` for one section; that is what the detectors and pipeline consume.

The prompt templates (`DISTILL_PROMPT`, `TASK_PROMPT`, `NUDGE_PROMPT`, `VALIDATOR_PROMPT`, `REWRITE_PROMPT`, `VERIFY_PROMPT`) are defaults for text fields, so users can edit them on the page. Placeholders are `{loop}`, `{result}`, `{brief}`, `{request}`, `{output}`, `{reply}`, `{text}`.

### lg/detect.py

Pure functions over text and message lists. No I/O, no model calls, no settings objects beyond the plain dict from `section()`.

Text loops, in the order `text_loop` tries them:

- `exact_loop`: the tail ends in the same passage repeated. It takes a bounded window, searches for a 48-char probe of the tail earlier in the window, and bisects the suffix for the smallest periodic start. Short periods (up to `SHORT_PERIOD`) count as "runs" (`!!!!`, `...`) with their own length limits.
- `near_loop`: reworded repeats. Most of the recent words sit in 8-grams seen at least 3 times, with other words in between (`detect.near_coverage`).
- `sentence_loop`: a small set of sentences said over and over in any order. Code fences are blanked first, because code drafts repeat short lines legitimately.

`StreamDetector` accumulates deltas per channel (reasoning / content / per tool-call index) and runs `text_loop` every `detect.check_every` chars. `tool_args` gets `tool_args_factor` times the room, since file contents repeat more than prose.

Across turns:

- `rounds_of` groups each assistant message with its tool results into a "round", keyed by `call_signature` (tool name + canonical args, or the words said when no tool is called) and a digest of the results.
- `history_loop` checks three shapes in order: the conversation ends in the same round or short cycle `min_rounds` times; the last round already appeared `window_repeats` times in the last `window_rounds`; the last `error_rounds` calls went to the same tool with the same error digest. `history.same_result` decides whether the result digest is part of the key (polling a job with changing output must not count).
- `trim_short_repeats` cuts old thinking where a short standalone line comes back (the Qwen4 "Let me run." loop; the rule is the one measured in clothespin/qwen4-35b-a3b-looping-fix).
- `repeated_rounds` finds finished runs of identical rounds inside the conversation for the cleaner; a run at the very end is left to `history_loop` and the fixes.

### lg/pipeline.py

The repairs. `Recovery` holds one fix run: the original body and headers, the `Loop` that triggered it, the partial streamed reply if any, and the `Memory`.

- `run()` walks `strategy.order`, skipping fixes disabled or inapplicable (`manual` skips inline, `long` skips inline and restore). A reply that loops again, or repeats the same tool call, or is empty, counts as a failure (`Failed`). With `verify.enabled`, each candidate is checked; the best by (agreed, score, order) is returned. `strategy.run_all` tries every fix anyway.
- `inline` (qwengate issue #44): drops the redundant rounds, puts the result the model kept asking for in a `<tool-result>` block in a user note, and tells it to move on. No helper model. `latest_result` also surfaces an earlier fuller run of the same call, because Qwen Code answers a repeated read with "Wasted call".
- `distill`: `condense()` renders the conversation as text (skipping redundant rounds, appending the cut-off partial), splits it into chunks of `distill.max_input_chars`, asks the helper model for a brief per chunk, and merges if the merge fits. `distill()` then has the original model do the task from the brief plus the last user messages and latest tool result. `distill.remember` stores the brief in `Memory` so later requests of the same conversation use it instead.
- `restore`: finds what in the context causes the loop, then fixes it.
  - `atoms()` groups messages that can be removed together (a tool call with its results).
  - `probe()` runs the original model on a changed context (capped tokens, fixed seed) and `judge()` decides if the probe loops: rules first, then the validator model per `validator.mode`.
  - `gallop()` removes the last 1, 2, 4, 8 atom groups until the loop stops, then bisects; `halves()` does the same from the middle. `restore.search` picks.
  - `bisect_text()` narrows the found message down to the smallest span whose removal stops the loop, splitting at line breaks / sentence ends / spaces (`split_point`).
  - The culprit span is rewritten (helper model, `restore.rewrite_prompt`) or removed, in the found message and in every later message that copied it. `restore.remember` patches `Memory` so later requests keep the change.
- `verify()` shows the new reply to the original model with the old context (`replay` mode, fast via the engine's prompt cache) or as a quoted transcript, and reads a JSON verdict. A check that itself loops is retried in transcript mode.
- `Memory` is what earlier fixes learned, applied to later requests of the same conversation: `cuts` (text already streamed, now known clean), `patches` (replaced message texts, keyed by digest), `briefs` (remembered distill briefs). Lost on restart, by design.
- `loop_before_sending` is the pre-send trigger: manual fixes look at the last assistant message for a still-visible loop; otherwise `history_loop`, then `trigger.context_chars`.

### lg/upstream.py

`ChatStream` is one streaming request to an OpenAI-style server, read on its own thread into a queue. The consumer's `tick` runs about once a second even while the engine is silent, and an exception from `tick` (client gone, Fix now pressed) closes the socket, which makes the engine stop generating. `close()` shuts the socket down in both directions on purpose: with a full buffer and a half-open socket the engine's write would block forever. Idle silence past `server.idle_timeout_s` raises `UpstreamError` 504. Non-200 or non-event-stream answers become `UpstreamError` with the engine's own status and body, so errors keep their shape for the client.

`Reply` assembles chunks into content, reasoning, tool calls (by index), finish reason, usage, and extra engine fields. `add()` returns the new pieces as `(where, text, index)` for the detector.

### lg/server.py

- `App` holds the shared state: `Memory`, the `active` request table (what the status page shows), the `armed` flag for the Fix now button between replies, and the event log (`events.jsonl`, trimmed to `log.keep_events`).
- `Handler.handle_any` routes: `/loopguard*` to the control API, `POST .../chat/completions` to `chat()`, everything else to `passthrough`. All methods map to it.
- Control API: `GET api/status`, `GET api/config`, `PUT api/config` (all-or-nothing, returns per-key errors), `POST api/fix`, `api/disarm`, `api/stop`. Writes need the `X-Loopguard: 1` header (a plain web page cannot send it without permission); reads and writes need `server.control_key` or a local address (`LOCAL`, plus the Docker gateway address read from `/proc/net/route` when containerized).
- `Out` writes the client-facing reply (see the request flow above). `GAVE_UP` is the message when every fix failed and `output.on_failure` is `partial`.
- `make_server` picks IPv4/IPv6 from the listen address and binds one `App` per server.

### lg/ui.html

One self-contained file served at `/loopguard/`: settings sections generated from the schema the API returns, the live status (engine reachable, active requests, recent fixes), and the Fix now button. No external assets.

## Concurrency model

One thread per connection (`ThreadingHTTPServer`), plus one reader thread per upstream request. Shared state is guarded by:

- `App.lock` for `active`, `armed`, `events`.
- `Config.lock` (an RLock, since `update` calls `snapshot`) for the settings.
- `Memory.lock` for the learned state.
- `ChatStream`'s queue for the socket; the consumer never touches the socket directly.

Deadlines are wall-clock (`strategy.max_seconds`, `restore.max_seconds`) checked in `tick` and before each probe.

## Tests

```
python3 -m unittest discover -s tests
```

`tests/fake_engine.py` is an OpenAI-style server whose model misbehaves on purpose: it loops forever while `POISON` is anywhere in its context, and it identifies which stage of a fix it is answering by markers in the prompt (`hand-over brief` for distill, `[loopguard] You are repeating` for inline, etc.). `Engine.script` overrides answers per stage; `engine.stages()` is how tests assert which fixes ran.

`tests/test_loopguard.py` covers, among others: pass-through of normal replies and non-chat paths; live-loop cutting in reasoning, content and tool args; hold vs cut midstream; the finish-reason fix; engine errors keeping their status; history-loop shapes; inline showing the real result; distill chunking and `remember`; restore finding recent and far-back causes, halving, user-message causes, and the probe length cap; the agreement check's three outcomes; cleaning (thinking trim, round collapse, extra_body merge); env vars winning over the file; control-API auth; and the detector's false-positive shapes (tables, rulers, number sequences).

When you change detection thresholds or a repair, add a case here first: the fake engine makes real end-to-end assertions cheap (one request, real HTTP, real SSE).

## Running it locally

```
python3 loopguard.py serve          # foreground, logs to this window
LOOPGUARD_SERVER_UPSTREAM=http://127.0.0.1:8080/v1 python3 loopguard.py serve
```

Settings live in `~/.qwen/loopguard/config.json` by default (`LOOPGUARD_HOME` moves it; the Docker image sets it to `/data`). The container image runs as uid 10001 with `/data` as a volume, and its healthcheck is `python loopguard.py status`.

## Conventions in this codebase

- Standard library only. Do not add a dependency for a few lines.
- Docstrings and comments are short and say why, not what. Match the existing voice.
- Settings never hard-code a key: add it to `SECTIONS` and read it with `section()` or `o[...]`.
- Detection stays pure; anything that talks to a model lives in `pipeline.py`.
- Errors that cross a process boundary are `UpstreamError` (from the engine) or `Failed` (a fix gave up); both carry a message meant for the settings page and `events.jsonl`.