"""Turns a request that loops into a good reply: inline, distill, restore (bisect), then the agreement check."""
from __future__ import annotations

import collections
import hashlib
import json
import threading
import time

from .config import section
from .detect import (Loop, StreamDetector, call_signature, exact_loop, history_loop, repeated_rounds, rounds_of, text_of,
                     trim_short_repeats)
from .upstream import ChatStream, Reply, UpstreamError

SYSTEM = ("system", "developer")


class Failed(Exception):
    """A fix could not produce a reply; the message says why."""


class Disagreed(Exception):
    """verify.on_disagree is "error" and the model did not agree."""


def fill(template: str, **values) -> str:
    """Replaces {name} once each, without touching braces in the values or elsewhere in the template."""
    out, rest = [], template
    while rest:
        hits = [(rest.find("{" + k + "}"), k) for k in values if "{" + k + "}" in rest]
        if not hits:
            break
        at, k = min(hits)
        out += [rest[:at], str(values[k])]
        rest = rest[at + len(k) + 2:]
    return "".join(out) + rest


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8", "surrogatepass")).hexdigest()


def with_text(message: dict, text: str) -> dict:
    """The message with its text replaced; pictures and other parts stay."""
    c = message.get("content")
    if isinstance(c, list):
        rest = [p for p in c if not (isinstance(p, dict) and p.get("type") == "text")]
        return {**message, "content": [{"type": "text", "text": text}, *rest] if rest else text}
    return {**message, "content": text}


def add_user_text(messages: list, text: str) -> list:
    """Adds a user turn, joined to the last message when that is the user's too (some templates refuse two in a row)."""
    if messages and messages[-1].get("role") == "user":
        return messages[:-1] + [with_text(messages[-1], text_of(messages[-1]) + "\n\n" + text)]
    return messages + [{"role": "user", "content": text}]


def render(messages: list, skip=()) -> list:
    """The conversation as text, one string per message."""
    out = []
    for i, m in enumerate(messages):
        if i in skip or m.get("role") in SYSTEM:
            continue
        lines = [f"[{m.get('role')}] {text_of(m).strip()}"]
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            lines.append(f"[tool call] {fn.get('name')}({fn.get('arguments')})")
        out.append("\n".join(lines))
    return out


def as_text(reply: Reply) -> str:
    calls = [f"[tool call] {c['function']['name']}({c['function']['arguments']})" for c in reply.tool_calls]
    return "\n".join([reply.content.strip(), *calls]).strip()


def read_json(text: str, key: str) -> dict | None:
    """The last JSON object in the text that has the key."""
    decoder, at = json.JSONDecoder(), text.rfind("{")
    while at >= 0:
        try:
            value, _ = decoder.raw_decode(text[at:])
            if isinstance(value, dict) and key in value:
                return value
        except ValueError:
            pass
        at = text.rfind("{", 0, at)
    return None


class Memory:
    """What earlier fixes learned, applied to later requests of the same conversation. Lost on restart."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cuts: collections.deque = collections.deque(maxlen=200)      # (field, text as sent, clean text)
        self.patches: collections.OrderedDict = collections.OrderedDict() # digest of a message text -> new text
        self.briefs: collections.deque = collections.deque(maxlen=50)     # (count, digest of the messages, brief messages)

    def patch(self, old: str, new: str):
        with self.lock:
            self.patches[digest(old)] = new
            while len(self.patches) > 500:
                self.patches.popitem(last=False)

    def clean(self, messages: list, o: dict) -> list:
        with self.lock:
            cuts, patches, briefs = list(self.cuts), dict(self.patches), list(self.briefs)
        out = []
        for m in messages:
            if m.get("role") == "assistant" and o["history.trim_loops"]:
                for name in ("content", "reasoning_content"):
                    s = m.get(name)
                    if not isinstance(s, str) or not s:
                        continue
                    for field, sent, clean in cuts:
                        if field == name and sent.strip() and s.lstrip().startswith(sent.strip()):
                            s = clean.rstrip() + "\n\n" + s.lstrip()[len(sent.strip()):].lstrip() if clean.strip() else s.lstrip()[len(sent.strip()):].lstrip()
                            break
                    loop = exact_loop(s, "reasoning" if name == "reasoning_content" else "content", section(o, "detect"))
                    if loop:
                        s = s[:loop.start]
                    if name == "reasoning_content" and o["history.trim_thinking"]:
                        s = trim_short_repeats(s, o["history.short_line_words"])
                    if s != m[name]:
                        m = {**m, name: s}
            if patches and digest(text_of(m)) in patches:
                m = with_text(m, patches[digest(text_of(m))])
            out.append(m)
        if o["history.collapse_rounds"]:
            drop = repeated_rounds(out, section(o, "history"))
            out = [m for i, m in enumerate(out) if i not in drop]
        for _ in range(10):                          # a brief can itself have been briefed again later
            hit = next((b for b in reversed(briefs) if b[0] <= len(out) and digest(out[:b[0]]) == b[1]), None)
            if not hit:
                break
            out = hit[2] + out[hit[0]:]
        return out


class Recovery:
    def __init__(self, o: dict, body: dict, headers: dict, loop: Loop, memory: Memory, partial: Reply | None = None,
                 tick=None, note=None):
        self.o, self.body, self.headers, self.loop, self.memory, self.partial = o, body, headers, loop, memory, partial
        self.messages: list = body["messages"]
        self.tick, self.note = tick or (lambda: None), note or (lambda text: None)
        self.steps: list = []
        self.culprit: dict | None = None
        self.deadline = time.monotonic() + o["strategy.max_seconds"]
        self.redundant = {i for idx in loop.rounds for i in idx}
        self.probes = 0

    # ------------------------------------------------------------ model calls

    def _call(self, base_url: str, key: str, body: dict, timeout: float | None = None) -> Reply:
        end = min(self.deadline, time.monotonic() + timeout) if timeout else self.deadline

        def tick():
            self.tick()
            if time.monotonic() > end:
                raise Failed("took too long")
        headers = {"Authorization": f"Bearer {key}"} if key else self.headers if base_url == self.o["server.upstream"] else {}
        reply, detector = Reply(), StreamDetector(section(self.o, "detect"))
        limit = self.o["detect.max_thinking_chars"]
        tokens = body.get("max_completion_tokens") or body.get("max_tokens")
        most = tokens * self.o["server.chars_per_token"] * 1.25 if tokens else float("inf")
        size = 0
        for chunk in ChatStream(base_url, body, headers, self.o["server.connect_timeout_s"], self.o["server.idle_timeout_s"], tick):
            for where, piece, index in reply.add(chunk) if chunk else ():
                reply.loop = detector.feed(where, piece, index)
                if not reply.loop and limit and where == "reasoning" and len(reply.reasoning) > limit:
                    reply.loop = Loop("exact", where, "thinking without an end", 1, limit)
                if reply.loop:
                    return reply
                size += len(piece)
            if size > most:                          # the engine ignores max_tokens: stop it by hanging up
                reply.finish = "length"
                return reply
        return reply

    def ask(self, stage: str, messages: list, **extra) -> Reply:
        """A helper step: condensing, judging, agreeing."""
        s = section(self.o, stage)
        body = {"model": s["model"] or self.body.get("model"), "messages": messages, "temperature": s["temperature"],
                "max_tokens": s["max_tokens"], **extra, **s["extra_body"]}
        return self._call(s["base_url"] or self.o["server.upstream"], s["api_key"] or (
            "" if s["base_url"] else self.o["server.upstream_api_key"]), body, s["timeout_s"])

    def generate(self, messages: list, **extra) -> Reply:
        """The original model, with everything the client asked for except the messages."""
        body = {**self.body, "messages": messages, "stream_options": {"include_usage": True}, **self.o["strategy.extra_body"], **extra}
        return self._call(self.o["server.upstream"], self.o["server.upstream_api_key"], body)

    def looping(self, reply: Reply) -> bool:
        return bool(reply.loop) or (bool(self.loop.signatures) and call_signature(reply.message()) in self.loop.signatures)

    # ------------------------------------------------------------ the run

    def run(self) -> tuple:
        """(name of the fix, Reply), or (None, None) when every fix failed."""
        found = []
        order = [x.strip() for x in self.o["strategy.order"].split(",") if x.strip()]
        skip = {"manual": ("inline",), "long": ("inline", "restore")}.get(self.loop.kind, ())
        for name in order:
            if not self.o[f"{name}.enabled"] or name in skip:
                continue
            step = {"name": name, "ok": False, "detail": "", "seconds": 0}
            self.steps.append(step)
            began = time.monotonic()
            try:
                reply = getattr(self, name)(step)
                if self.looping(reply):
                    raise Failed("the new reply looped too: " + (reply.loop.describe() if reply.loop else "it made the same call again"))
                if not as_text(reply):
                    raise Failed("the new reply was empty")
                step["ok"] = True
                agree, score = self.verify(reply) if self.o["verify.enabled"] else (True, 100)
                found.append((bool(agree), score, -len(found), name, reply))
            except (Failed, UpstreamError) as e:
                step["detail"] = (step["detail"] + "; " if step["detail"] else "") + str(e)
                self.note(f"{name}: {e}")
                continue
            finally:
                step["seconds"] = round(time.monotonic() - began, 1)
            if self.o["strategy.run_all"]:
                continue
            if agree or self.o["verify.on_disagree"] == "send":
                break
            if self.o["verify.on_disagree"] == "error":
                raise Disagreed(f"the model did not agree with the {name} reply")
        if not found:
            return None, None
        best = max(found, key=lambda f: f[:3])
        if best[3] == "distill" and (self.o["distill.remember"] or self.loop.kind == "long"):
            with self.memory.lock:
                self.memory.briefs.append((len(self.messages), digest(self.messages), self.brief_messages))
        return best[3], best[4]

    # ------------------------------------------------------------ inline (qwengate issue #44)

    def latest_result(self, limit: int) -> str:
        """The tool results at the end of the conversation. When an earlier run of the same call returned more, that too:
        Qwen Code answers a repeated read with "Wasted call, file unchanged", and the content is only in the first one."""
        def results(idx):
            return "\n\n".join(text_of(self.messages[i]) for i in idx[1:])
        rounds = rounds_of(self.messages)
        if not rounds or len(rounds[-1][2]) < 2 or rounds[-1][2][-1] != len(self.messages) - 1:
            return ""
        latest = results(rounds[-1][2])
        fullest = max((results(idx) for sig, _, idx in rounds if sig == rounds[-1][0]), key=len)
        parts = [latest] if len(fullest) <= len(latest) else [f"{latest}\n\nAn earlier run of the same call returned:\n", fullest]
        text = "".join(parts)
        return text if len(text) <= limit else text[:limit] + f"\n[cut: {len(text) - limit} more characters]"

    def inline(self, step: dict) -> Reply:
        self.note("trying again with the repeated steps removed and the known result in front of the model")
        messages = [m for i, m in enumerate(self.messages) if i not in self.redundant]
        shown = self.latest_result(self.o["inline.max_result_chars"]) if self.o["inline.show_result"] and self.loop.kind in ("tool", "error") else ""
        block = f"\nThis is the result you already have:\n<tool-result>\n{shown}\n</tool-result>" if shown else ""
        step["detail"] = f"dropped {len(self.redundant)} repeated messages" if self.redundant else "added a note"
        return self.generate(add_user_text(messages, fill(self.o["inline.prompt"], loop=self.loop.describe(), result=block)))

    # ------------------------------------------------------------ fix 1: distill

    def condense(self, step: dict) -> str:
        parts = render(self.messages, self.redundant)
        if self.partial:
            clean = as_text(self.partial)
            if self.loop.where == "content":
                clean = self.partial.content[:self.loop.start]
            if clean.strip():
                parts.append(f"[assistant, cut off when it began to loop] {clean.strip()}")
        limit, chunks = self.o["distill.max_input_chars"], [""]
        for p in parts:
            for at in range(0, len(p), limit):       # one message longer than the limit is split
                piece = p[at:at + limit]
                if chunks[-1] and len(chunks[-1]) + len(piece) + 2 > limit:
                    chunks.append("")
                chunks[-1] += ("\n\n" if chunks[-1] else "") + piece
        prompt = fill(self.o["distill.prompt"], loop=self.loop.describe())
        briefs = []
        for n, chunk in enumerate(chunks, 1):
            part = f" This is part {n} of {len(chunks)}; cover only this part." if len(chunks) > 1 else ""
            self.note("condensing the conversation" + (f", part {n} of {len(chunks)}" if part else ""))
            briefs.append(self._brief(f"{prompt}{part}\n\n<transcript>\n{chunk}\n</transcript>"))
        if len(briefs) > 1:
            joined = "\n\n".join(f"Part {n}:\n{b}" for n, b in enumerate(briefs, 1))
            if len(joined) > limit:                  # merging would not fit either: the parts stand on their own
                return joined
            self.note("merging the parts")
            briefs = [self._brief(f"{prompt}\n\nThe transcript was condensed in parts. Merge them into one brief; later parts win.\n\n{joined}")]
        step["detail"] = f"{sum(map(len, parts))} characters condensed to {len(briefs[0])}"
        return briefs[0]

    def _brief(self, text: str) -> str:
        r = self.ask("distill", [{"role": "user", "content": text}])
        if r.loop:
            raise Failed("the condensing model looped")
        if not r.content.strip():
            raise Failed("the condensing model wrote nothing" + (" but thinking; raise its max tokens" if r.reasoning else ""))
        return r.content.strip()

    def distill(self, step: dict) -> Reply:
        brief = self.condense(step)
        users = [m for m in self.messages if m.get("role") == "user" and (text_of(m).strip() or isinstance(m.get("content"), list))]
        kept = users[-self.o["distill.keep_user_messages"]:]
        shown = self.latest_result(self.o["distill.keep_result_chars"])
        text = fill(self.o["distill.task_prompt"], brief=brief, request="\n\n".join(text_of(m) for m in kept),
                    result=f"\n<latest_tool_result>\n{shown}\n</latest_tool_result>\n" if shown else "")
        media = [p for m in kept if isinstance(m.get("content"), list) for p in m["content"] if isinstance(p, dict) and p.get("type") != "text"]
        system = [m for m in self.messages if m.get("role") in SYSTEM] if self.o["distill.keep_system"] else []
        self.brief_messages = system + [{"role": "user", "content": [{"type": "text", "text": text}, *media] if media else text}]
        self.note("answering from the condensed conversation")
        return self.generate(self.brief_messages)

    # ------------------------------------------------------------ fix 2: restore and bisect

    def judge(self, reply: Reply) -> bool:
        """The validator: is this output looping?"""
        mode = self.o["validator.mode"]
        if mode != "model" and self.looping(reply):
            return True
        if mode == "rules":
            return False
        shown = (reply.reasoning + "\n" + as_text(reply)).strip()[-self.o["validator.tail_chars"]:]
        r = self.ask("validator", [{"role": "user", "content": fill(self.o["validator.prompt"], loop=self.loop.describe(), output=shown)}])
        verdict = None if r.loop else read_json(r.content, "looping")
        return bool(verdict["looping"]) if verdict else self.looping(reply)

    def probe(self, messages: list) -> bool:
        """Runs the original model on a changed context. True when it still loops."""
        o = self.o
        cap = o["restore.probe_max_tokens"]
        if self.loop.where != "history" and self.loop.kind not in ("manual", "long"):   # no need to run far past the point where it began
            begins = self.loop.start + (len(self.partial.reasoning) if self.partial and self.loop.where != "reasoning" else 0)
            cap = min(cap, max(256, (begins + 6000) // 3))
        extra = {"max_tokens": cap, "seed": o["restore.probe_seed"]}
        if o["restore.probe_temperature"].strip():
            extra["temperature"] = float(o["restore.probe_temperature"])
        for run in range(o["restore.runs_per_probe"]):
            if self.probes >= o["restore.max_probes"] or time.monotonic() > self.restore_end:
                raise OutOfProbes()
            self.probes += 1
            self.note(f"test reply {self.probes}")
            extra["seed"] = o["restore.probe_seed"] + run
            body = {k: v for k, v in extra.items()}
            if "max_completion_tokens" in self.body:
                body["max_completion_tokens"] = body.pop("max_tokens")
            self.last_probe = self.generate(messages, **body)
            if self.judge(self.last_probe):
                return True
        return False

    def atoms(self) -> list:
        """Index groups that can be removed without breaking the conversation: a tool call goes with its results."""
        groups: list = []
        ask = max((i for i, m in enumerate(self.messages) if m.get("role") == "user"), default=-1)
        for i, m in enumerate(self.messages):
            if m.get("role") in ("tool", "function") and groups and groups[-1][-1] == i - 1:
                groups[-1].append(i)
            elif i != ask and (m.get("role") not in SYSTEM or self.o["restore.include_system"]):
                groups.append([i])
        return groups

    def restore(self, step: dict) -> Reply:
        self.restore_end = min(self.deadline, time.monotonic() + self.o["restore.max_seconds"])
        self.note("restoring the old context to find what causes the loop")
        old = self.messages
        exact = True
        try:
            if not self.probe(old):
                step["detail"] = "the loop did not come back with the same context"
                if self.last_probe.finish in ("stop", "tool_calls"):
                    return self.last_probe
                return self.generate(old)
            group, self.gone = self.gallop() if self.o["restore.search"] == "gallop" else self.halves()
        except OutOfProbes:
            raise Failed(f"no cause found within {self.probes} test replies")
        try:
            at, a, b = self.bisect_text(group)
        except OutOfProbes:
            at, a, b = self.narrowed
            exact = False
        text = text_of(old[at])
        found = text[a:b]
        self.culprit = {"message": at, "role": old[at].get("role"), "start": a, "end": b, "text": found,
                        "before": text[max(0, a - 80):a], "after": text[b:b + 80],
                        "whole_message": (a, b) == (0, len(text)), "narrowed_fully": exact, "test_replies": self.probes,
                        "newer_messages_dropped": len(self.gone)}
        step["detail"] = f"cause: {b - a} characters in message {at + 1} ({old[at].get('role')}), {self.probes} test replies"
        self.note(f"the loop comes from message {at + 1} ({old[at].get('role')}): " + " ".join(found.split())[:160])
        options = [self.o["restore.placeholder"]]
        if self.o["restore.action"] == "rewrite":
            try:
                options.insert(0, self._brief(fill(self.o["restore.rewrite_prompt"], text=found)))
            except (Failed, UpstreamError) as e:
                step["detail"] += f"; rewriting failed ({e})"
        for gone in (set(), self.gone) if self.gone else (set(),):      # keep the newer messages if the change alone is enough
            for new in options:
                changed = {}                         # the model copies bad text into later messages: change every copy
                for i, m in enumerate(old):
                    t = text_of(m)
                    if i == at:
                        changed[i] = text[:a] + new + text[b:]
                    elif len(found.strip()) >= 8 and found.strip() in t and m.get("role") not in SYSTEM:
                        changed[i] = t.replace(found.strip(), new)
                reply = self.generate([with_text(m, changed[i]) if i in changed else m for i, m in enumerate(old) if i not in gone])
                if not self.looping(reply):
                    self.culprit["replaced_with"] = new
                    if self.o["restore.remember"]:
                        for i, t in changed.items():
                            self.memory.patch(text_of(old[i]), t)
                    return reply
        return reply

    def _loops_without(self, groups: list) -> bool:
        drop = {i for g in groups for i in g}
        return self.probe([m for i, m in enumerate(self.messages) if i not in drop])

    def _ask(self) -> list:
        """The user's latest message: the only place left when removing everything else does not help."""
        asks = [i for i, m in enumerate(self.messages) if m.get("role") == "user"]
        if not asks:
            raise Failed("the loop does not depend on the conversation")
        return asks[-1:]

    def gallop(self) -> tuple:
        """(the group that starts the loop, indexes of newer messages that must go too). Works back from the end."""
        left = self.atoms()
        bad, step = 0, 1                             # removing the last `bad` groups still loops
        while True:
            if bad == len(left):
                return self._ask(), set()
            good = min(step, len(left))
            if not self._loops_without(left[-good:]):
                break
            bad, step = good, good * 2
        while good - bad > 1:
            mid = (good + bad) // 2
            if self._loops_without(left[-mid:]):
                bad = mid
            else:
                good = mid
        group, newer = left[-good], left[len(left) - good + 1:]
        if newer and self._loops_without([group]):   # newer messages hold copies of it
            return group, {i for g in newer for i in g}
        return group, set()

    def halves(self) -> tuple:
        """The same answer by halving from the middle."""
        left = self.atoms()
        if not left or self._loops_without(left):
            return self._ask(), set()
        while len(left) > 1:
            older, newer = left[:len(left) // 2], left[len(left) // 2:]
            if not self._loops_without(newer):
                left = newer
            elif not self._loops_without(older):
                left = older
            else:                                    # both halves hold it: look in the older, leave the newer out
                group, gone = left[len(left) // 2 - 1], {i for g in newer for i in g}
                return group, gone
        return left[0], set()

    def bisect_text(self, indexes: list) -> tuple:
        """(message index, start, end) of the smallest text found whose removal stops the loop."""
        at = max(indexes, key=lambda i: len(text_of(self.messages[i])))
        text = text_of(self.messages[at])
        a, b = 0, len(text)
        self.narrowed = (at, a, b)

        def still_loops(x: int, y: int) -> bool:
            return self.probe([with_text(m, text[:x] + text[y:]) if i == at else m
                               for i, m in enumerate(self.messages) if i not in self.gone])
        if len(indexes) > 1 and still_loops(0, b):   # emptying the text is not enough: the call itself has to go
            self.gone |= set(indexes)
            return at, a, b
        while b - a > self.o["restore.min_chars"]:
            mid = split_point(text, a, b)
            if not still_loops(mid, b):
                a = mid
            elif not still_loops(a, mid):
                b = mid
            else:
                break
            self.narrowed = (at, a, b)
        return at, a, b

    # ------------------------------------------------------------ the agreement check

    def verify(self, reply: Reply) -> tuple:
        """(agrees, score). Agrees is None when the model gave no clear answer."""
        self.note("asking the model if this is what it meant")
        o = self.o
        question = fill(o["verify.prompt"], loop=self.loop.describe(), reply=as_text(reply))
        for mode in dict.fromkeys((o["verify.context"], "transcript")):      # the old context can loop here too: then quote it
            if mode == "replay":
                extra = {"tools": self.body["tools"], "tool_choice": "none"} if self.body.get("tools") else {}
                messages = add_user_text(self.messages, question)
            else:
                shown = "\n\n".join(render(self.messages, self.redundant))[-o["verify.transcript_chars"]:]
                extra, messages = {}, [{"role": "user", "content": f"<conversation>\n{shown}\n</conversation>\n\n{question}"}]
            began = time.monotonic()
            step = {"name": "agreement", "ok": True, "detail": "", "seconds": 0}
            self.steps.append(step)
            try:
                r = self.ask("verify", messages, **extra)
                verdict = None if r.loop else read_json(r.content, "agree")
            except (Failed, UpstreamError) as e:
                r, verdict = None, None
                step["detail"] = str(e)
            step["seconds"] = round(time.monotonic() - began, 1)
            if verdict:
                score = verdict.get("score")
                score = max(0, min(100, score)) if isinstance(score, (int, float)) and not isinstance(score, bool) else 100 if verdict["agree"] else 0
                agree = verdict["agree"] is True and score >= o["verify.min_score"]
                step["ok"], step["detail"] = agree, f"score {score:g}: {str(verdict.get('reason', ''))[:300]}"
                self.note(("it agrees" if agree else "it does not agree") + f", {step['detail']}")
                return agree, score
            step["ok"] = False
            step["detail"] = step["detail"] or ("it looped on the old context" if r and r.loop else "no clear answer")
        return None, 50


class OutOfProbes(Exception):
    pass


def split_point(text: str, a: int, b: int) -> int:
    """Near the middle, at a line break, a sentence end or a space when there is one close by."""
    mid, reach = (a + b) // 2, (b - a) // 4
    for sep in ("\n", ". ", " "):
        hits = [p + len(sep) for p in (text.rfind(sep, mid - reach, mid), text.find(sep, mid, mid + reach)) if p >= 0]
        hits = [p for p in hits if a < p < b]
        if hits:
            return min(hits, key=lambda p: abs(p - mid))
    return mid


def loop_before_sending(messages: list, o: dict, manual: bool) -> Loop | None:
    """The reason to fix a request before it is sent, or None."""
    if manual:
        for m in reversed(messages):                 # an interrupted loop is often still there, in the last reply
            if m.get("role") == "assistant":
                for name, where in (("content", "content"), ("reasoning_content", "reasoning")):
                    s = m.get(name)
                    if isinstance(s, str) and (hit := exact_loop(s, where, section(o, "detect"))):
                        return Loop("manual", "history", hit.unit)
                break
        repeated = history_loop(messages, section(o, "history"))
        return Loop("manual", "history", repeated.unit if repeated else "", signatures=repeated.signatures if repeated else (),
                    rounds=repeated.rounds if repeated else [])
    if o["trigger.history"] and (loop := history_loop(messages, section(o, "history"))):
        return loop
    size = sum(len(text_of(m)) + sum(len(str(c)) for c in m.get("tool_calls") or []) for m in messages)
    if o["trigger.context_chars"] and size > o["trigger.context_chars"]:
        return Loop("long", "history", f"{size} characters")
    return None
