# loopguard

A small proxy that stops a local model from repeating itself forever, and repairs the reply.

```
your agent  ->  loopguard :8099  ->  Strata / Basalt / Amperite / llama.cpp :8080
```

It speaks the OpenAI chat API on both sides, so the agent and the engine need no changes. Plain Python, no dependencies.

## Run it

```
docker compose up -d --build
```

1. Open <http://127.0.0.1:8099/loopguard/> and set **Server > Engine address** to your engine, ending in `/v1`:
   - engine on another machine: `http://192.168.1.20:8080/v1`
   - engine on this computer: leave `http://host.docker.internal:8080/v1`. The engine must listen on `0.0.0.0`, not only `127.0.0.1`.
2. Give your agent the base URL `http://127.0.0.1:8099/v1`. The model name and API key stay the same.

For Qwen Code that is `baseUrl` in `~/.qwen/settings.json`:

```json
{
  "modelProviders": {
    "openai": [
      { "id": "your-model-id", "envKey": "LOCAL_API_KEY", "baseUrl": "http://127.0.0.1:8099/v1" }
    ]
  },
  "env": { "LOCAL_API_KEY": "anything, or your engine's key" },
  "security": { "auth": { "selectedType": "openai" } },
  "model": { "name": "your-model-id" }
}
```

Logs: `docker compose logs -f`. Stop: `docker compose down`. Your settings live in the `loopguard` volume and survive both; `docker compose down -v` deletes them.

Without Docker: `python3 loopguard.py serve` (Python 3.9 or newer).

## Ask for a fix yourself

- **Fix now** on the settings page stops the running reply and repairs it, or repairs the next request.
- `docker exec loopguard python loopguard.py fix` does the same.
- `/loopfix` in Qwen Code: copy `qwen-command/loopfix.md` to `~/.qwen/commands/`. Any message that contains `[[loopfix]]` works in any agent.

## What it does

**Before each request** it cleans the conversation, so an old loop cannot start a new one:

- cuts old thinking where a short line comes back ("Let me run." ... "Let me run.")
- removes finished runs of the same tool call, keeping the first
- removes the part of a reply that it cut earlier

**It steps in** when the conversation ends in repeated steps (same call and result 3 times, a cycle of up to 4 steps, the same step 4 times in 12, the same error 5 times), or when the reply being streamed starts to loop, even reworded.

**Then it repairs**, in this order, until one gives a good reply:

1. **Point at the result.** Drops the repeated steps, shows the result the model kept asking for, and says to move on.
2. **Distil.** Another model condenses the conversation into a brief. The original model does the next step from it in one go.
3. **Restore and bisect.** Loads the old context again, takes away the last 1, 2, 4, 8 steps until the loop stops, and narrows down to the text that causes it. That text is rewritten or removed everywhere.

**Agreement check.** The original model sees the new reply together with the old context: is this what you meant? If not, the next fix runs, and the best reply is sent. You can turn it off.

## Settings

Every setting is on the page and in `config.json` in the volume. Any of them can also be fixed from `compose.yaml` as an environment variable, `LOOPGUARD_<SECTION>_<NAME>`, for example `LOOPGUARD_SERVER_UPSTREAM`. The page then shows it as read-only.

| Setting | Why look at it |
| --- | --- |
| `request.extra_body` | Overrides sampling for every request. See the next section. |
| `distill.model`, `distill.base_url` | Empty means the same model writes the brief. A second model is a better judge of a stuck one. The same goes for `validator.*`. |
| `restore.max_probes`, `restore.max_seconds` | Each test reply is a real generation. With a very long conversation every one can take minutes. |
| `distill.remember` | Keeps using the brief for the rest of the conversation. |
| `trigger.context_chars` | Condenses once the conversation is this long, before anything loops. Off by default. |
| `detect.max_thinking_chars` | Cuts thinking that circles without repeating its words. Off by default. |

## What the evidence says about Qwen loops

| Advice | Verdict | Source |
| --- | --- | --- |
| Raise the temperature, do not lower it | **Supported.** Lower temperature loops more in two studies. Qwen's card gives 1.0 for Qwen4 with thinking. | [2512.12895](https://arxiv.org/abs/2512.12895), [2601.05693](https://arxiv.org/abs/2601.05693), [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Trim repeated short lines from old thinking | **Supported,** by one author's tests on Strata and llama.cpp. On by default here. | [clothespin](https://github.com/clothespin/qwen4-35b-a3b-looping-fix/blob/main/README.md) |
| Strip all old thinking | **Not for tool-call loops:** removing it did not stop them in tests. Qwen4 keeps old thinking by design. | [Qwen4 #16](https://github.com/QwenLM/Qwen4/issues/16) |
| Remove repeated calls, add a user message at the end | **Supported.** More copies in the context mean more loops; a user message at the end worked best. On by default here. | [Qwen4 #16](https://github.com/QwenLM/Qwen4/issues/16) |
| `</think>` as a stop token | **Do not.** The reply would end before the answer or the tool call. Strata already stops on `<\|im_end\|>`. | Strata source |
| Repetition penalty 1.05 | **Not recommended** by Qwen's card, which keeps it at 1.0. It names presence penalty, 0 to 2, for endless repetition. | [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Zero two heads in layer 39 | **Unproven.** Single reports, no benchmark. | [HF #130](https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/130), [Strata #9003](https://github.com/Niko1221/Strata/issues/9003) |

To try Qwen's own sampling, put this in **Every request > Extra request fields**:

```json
{ "temperature": 1.0, "top_p": 0.95, "top_k": 20 }
```

If it still loops, add `"presence_penalty": 0.5` and go up slowly: high values can mix languages.

## Limits

- Only `/v1/chat/completions` is guarded. `/v1/messages` and `/v1/responses` pass straight through, as do requests with `n` above 1 or `logprobs`.
- Text that was already streamed cannot be taken back. Set `output.midstream` to `hold` to see only finished replies.
- Trimming old thinking needs an agent that sends it back. Qwen Code does. If the agent drops it, Strata puts back its own untrimmed copy.
- What it learned (briefs, replaced text) is forgotten when it restarts.
- `events.jsonl` in the volume holds pieces of your conversations. Turn it off with `log.save_file`.
- The model API has no password of its own. The compose file publishes it on this computer only.

## Development

Plain Python, standard library only, Python 3.9 or newer. [DEVELOPMENT.md](DEVELOPMENT.md) explains the architecture: the request flow through the proxy, each module (`config`, `detect`, `pipeline`, `upstream`, `server`), the settings schema that drives the page and the env vars, the concurrency model, and how the tests use a fake engine that loops on purpose.

Tests: `python3 -m unittest discover -s tests`
