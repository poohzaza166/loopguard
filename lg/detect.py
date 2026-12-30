"""Loop detection. Pure functions over text and message lists: no I/O, no model calls."""
from __future__ import annotations

import collections
import hashlib
import json
import re
from dataclasses import dataclass, field

WORD = re.compile(r"[^\W\d_]+")
SENTENCE = re.compile(r"(?:[^.!?。！？\n]|[.!?](?=\S))+[.!?。！？]*")
FENCED = re.compile(r"```.*?(?:```|\Z)", re.S)
PROBE = 48          # chars of the tail searched for an earlier copy
RULES = set(" \t-=_*#~|+")       # table padding and rulers: long runs of these are normal
SHORT_PERIOD = 8    # up to this period a repeat is a "run" (!!!!, ..., 0, 0, 0,) and needs its own length limit


@dataclass
class Loop:
    kind: str                 # run | exact | near | sentence | tool | text | error | manual | long
    where: str                # reasoning | content | tool_args | history
    unit: str = ""            # what repeats
    repeats: int = 0
    start: int = 0            # text loops: offset where the first repeat begins (text before it is clean)
    signatures: tuple = ()    # history loops: the repeated round signatures
    rounds: list = field(default_factory=list)   # history loops: message index lists that are redundant

    def describe(self) -> str:
        unit = " ".join(self.unit.split())
        unit = unit if len(unit) <= 160 else unit[:157] + "..."
        if self.kind == "manual":
            return "the user stopped you and asked for a fix" + (f"; what repeated: {unit}" if unit else "")
        if self.kind == "long":
            return f"the conversation is very long: {unit}"
        if self.where == "history":
            return f"the same step {self.repeats} times: {unit}"
        return f"{self.where} repeated about {self.repeats} times ({self.kind}): {unit}"


# ---------------------------------------------------------------- text loops

def _periodic_start(s: str, period: int) -> int:
    """Smallest offset i such that s[i:] has this period."""
    lo, hi = 0, len(s) - period
    while lo < hi:                                   # periodicity of a suffix is monotone, so bisect it
        mid = (lo + hi) // 2
        if s[mid + period:] == s[mid:len(s) - period]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def exact_loop(text: str, where: str, o: dict, factor: int = 1) -> Loop | None:
    """The text ends in the same passage repeated `min_repeats` times or more."""
    repeats = o["min_repeats"]
    run_chars = (o["run_chars_reasoning"] if where == "reasoning" else o["run_chars_output"]) * factor
    min_chars = o["min_chars"] * factor
    long_run = o["run_chars_output"] * factor
    window = text[-(max(repeats * o["max_period"], min_chars, long_run) + PROBE):]
    base = len(text) - len(window)

    def found(period: int, kind: str) -> Loop:
        at = _periodic_start(window, period)
        return Loop(kind, where, window[at:at + period], (len(window) - at) // period, base + at + period)

    if len(window) >= run_chars:
        for p in range(1, SHORT_PERIOD + 1):
            need = max(run_chars, long_run) if set(window[-p:]) <= RULES else run_chars
            if len(window) >= need and window[-need + p:] == window[-need:-p]:
                return found(p, "run")
    if len(window) <= PROBE or set(window[-PROBE:]) <= RULES:
        return None
    probe, at = window[-PROBE:], len(window) - PROBE
    for _ in range(12):                              # the probe may also occur inside one period: try a few distances
        at = window.rfind(probe, 0, at + PROBE - 1)
        if at < 0:
            return None
        p = len(window) - PROBE - at
        need = max(repeats * p, min_chars)
        if p > SHORT_PERIOD and need <= len(window) and window[-need + p:] == window[-need:-p]:
            return found(p, "exact")
    return None


def near_loop(text: str, where: str, o: dict) -> Loop | None:
    """Most of the recent words sit in passages already seen several times, with other words in between."""
    tail = text[-60 * o["near_window_words"]:]
    base = len(text) - len(tail)
    spans = [(m.group().lower(), m.start()) for m in WORD.finditer(tail)]
    window, n, need = o["near_window_words"], 8, 3
    if len(spans) < window:
        return None
    words = [w for w, _ in spans]
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    seen: dict = collections.defaultdict(list)
    for i, g in enumerate(grams):
        seen[g].append(i)
    first = len(words) - window
    covered = bytearray(len(words))
    for i in range(max(0, first - n), len(grams)):
        if len(seen[grams[i]]) >= need:
            covered[i:i + n] = b"\1" * n
    if sum(covered[first:]) < o["near_coverage"] * window:
        return None
    top = max((g for g in grams[first:]), key=lambda g: len(seen[g]))
    return Loop("near", where, " ".join(top), len(seen[top]), base + spans[seen[top][1]][1])


def sentence_loop(text: str, where: str, o: dict) -> Loop | None:
    """The recent sentences are a small set said over and over ("Let's do it." "Wait..."), in any order."""
    tail = text[-12000:]
    base = len(text) - len(tail)
    prose = FENCED.sub(lambda m: "\n" * len(m.group()), tail)      # code drafts repeat short lines all the time
    said = []
    for m in SENTENCE.finditer(prose):
        words = WORD.findall(m.group().lower())
        if len(words) >= 3 or (words and m.group()[-1] in ".!?。！？"):
            said.append((" ".join(words), m.start()))
    window = o["sentence_window"]
    if len(said) < window:
        return None
    said = said[-window:]
    counts = collections.Counter(k for k, _ in said)
    if sum(c for c in counts.values() if c >= 3) < o["sentence_share"] * window:
        return None
    top, c = counts.most_common(1)[0]
    return Loop("sentence", where, top, c, base + [at for k, at in said if k == top][1])


def text_loop(text: str, where: str, o: dict) -> Loop | None:
    loop = exact_loop(text, where, o, o["tool_args_factor"] if where == "tool_args" else 1)
    if loop or where == "tool_args" or o["near"] == "off" or (o["near"] == "reasoning" and where != "reasoning"):
        return loop
    return near_loop(text, where, o) or sentence_loop(text, where, o)


class StreamDetector:
    """Feeds on deltas and looks at the text every `check_every` chars."""

    def __init__(self, options: dict):
        self.o = options
        self.text = {"reasoning": "", "content": ""}
        self.args: dict = {}
        self._next: dict = {}

    def feed(self, where: str, piece: str, index: int = 0) -> Loop | None:
        if where == "tool_args":
            text = self.args[index] = self.args.get(index, "") + piece
        else:
            text = self.text[where] = self.text[where] + piece
        if not self.o[{"reasoning": "in_reasoning", "content": "in_output", "tool_args": "in_tool_args"}[where]]:
            return None
        key = (where, index)
        if len(text) < self._next.get(key, self.o["check_every"]):
            return None
        self._next[key] = len(text) + self.o["check_every"]
        return text_loop(text, where, self.o)


# ---------------------------------------------------------------- loops across turns

def text_of(message: dict) -> str:
    c = message.get("content")
    if isinstance(c, list):
        return "\n".join(p.get("text", "") if p.get("type") == "text" else f"[{p.get('type', 'part')}]"
                         for p in c if isinstance(p, dict))
    return c if isinstance(c, str) else "" if c is None else json.dumps(c, ensure_ascii=False)


def canonical_args(args) -> str:
    try:
        value = json.loads(args) if isinstance(args, str) else args
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except ValueError:
        return str(args).strip()


def call_signature(message: dict) -> tuple:
    """What an assistant message does, without ids: its tool calls, or its text when it calls nothing."""
    calls = tuple(sorted((c.get("function", {}).get("name") or "", canonical_args(c.get("function", {}).get("arguments") or ""))
                         for c in message.get("tool_calls") or []))
    if calls:
        return ("call",) + calls
    said = " ".join(WORD.findall(text_of(message).lower()))
    return ("say", said) if len(said) >= 12 else ()  # "Done." several times in a row is not a loop


def rounds_of(messages: list) -> list:
    """[(signature, result digest, [message indexes])] for every assistant message and the tool results under it."""
    out = []
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            out.append([call_signature(m), hashlib.sha256(), [i]])
        elif m.get("role") in ("tool", "function") and out:
            out[-1][1].update(text_of(m).strip().encode("utf-8", "replace") + b"\0")
            out[-1][2].append(i)
    return [(sig, h.hexdigest(), idx) for sig, h, idx in out]


ERROR = re.compile(r"\b(error|errors|failed|failure|exception|traceback|invalid|denied|refused|cannot|can't|not found|no such|0 occurrences)\b", re.I)


def _round_unit(cycle: list) -> str:
    return "; ".join(f"{name}({args})" for sig, _, _ in cycle if sig[0] == "call" for name, args in sig[1:]) or cycle[0][0][1]


def history_loop(messages: list, o: dict) -> Loop | None:
    """The agent goes in circles across turns. Three shapes, checked in this order:

    1. the conversation ends in the same round, or the same short cycle of rounds, `min_rounds` times;
    2. the last round was already seen `window_repeats` times in the last `window_rounds`, with other steps between;
    3. the last `error_rounds` calls went to the same tool and got the same error back, whatever the arguments."""
    rounds = [r for r in rounds_of(messages) if r[0]]
    if not rounds:
        return None
    keys = [(sig, digest if o["same_result"] else "") for sig, digest, _ in rounds]
    for p in range(1, o["max_cycle"] + 1):
        k = 1
        while (k + 1) * p <= len(keys) and keys[len(keys) - (k + 1) * p:len(keys) - k * p] == keys[len(keys) - p:]:
            k += 1
        if k >= o["min_rounds"]:
            cycle = rounds[len(rounds) - p:]
            return Loop("tool" if any(s[0] == "call" for s, _, _ in cycle) else "text", "history", _round_unit(cycle), k,
                        signatures=tuple(s for s, _, _ in cycle), rounds=[idx for _, _, idx in rounds[len(rounds) - (k - 1) * p:]])
    last = rounds[-1]
    if last[0][0] != "call":
        return None
    recent = range(max(0, len(rounds) - o["window_rounds"]), len(rounds))
    same = [i for i in recent if keys[i] == keys[-1]]
    if o["window_repeats"] and len(same) >= o["window_repeats"]:
        return Loop("tool", "history", _round_unit([last]), len(same), signatures=(last[0],), rounds=[rounds[i][2] for i in same[:-1]])
    n, tools = o["error_rounds"], [name for name, _ in last[0][1:]]
    tail = rounds[-n:] if n else []
    if (len(tail) == n and n and all(s[0] == "call" and [name for name, _ in s[1:]] == tools and d == last[1] for s, d, _ in tail)
            and ERROR.search(" ".join(text_of(messages[i])[:600] for i in last[2][1:]))):
        return Loop("error", "history", f"{', '.join(tools)} keeps failing with: {text_of(messages[last[2][-1]])[:200]}", n,
                    signatures=(last[0],), rounds=[idx for _, _, idx in tail[:-1]])
    return None


# ---------------------------------------------------------------- cleaning the conversation

def trim_short_repeats(thinking: str, max_words: int) -> str:
    """Cuts old thinking where a short line standing alone comes back ("Let me run." ... "Let me run.").

    Qwen4 copies what followed that line last time, so lines after it make the next turn less able to stop thinking.
    The rule is the one measured in clothespin/qwen4-35b-a3b-looping-fix: 13 of 40 turns looped, 1 of 40 with it."""
    seen, at, lines = set(), 0, thinking.split("\n")
    for i, raw in enumerate(lines):
        line = raw.strip().lower()
        alone = line and not (i and lines[i - 1].strip()) and not (i + 1 < len(lines) and lines[i + 1].strip())
        if alone and len(line.split()) <= max_words and any(c.isalpha() for c in line):
            if line in seen:
                return thinking[:at].rstrip()
            seen.add(line)
        at += len(raw) + 1
    return thinking


def repeated_rounds(messages: list, o: dict) -> set:
    """Message indexes of repeats inside the conversation: every run of `min_rounds` or more identical rounds (or short
    cycles) that is already over keeps its first copy. A run at the very end is left to history_loop and the fixes."""
    rounds = rounds_of(messages)
    keys = [(sig, digest) for sig, digest, _ in rounds]
    drop, i = set(), 0
    while i < len(rounds):
        for p in range(1, o["max_cycle"] + 1):
            k = 1
            while keys[i + k * p:i + (k + 1) * p] == keys[i:i + p] and i + (k + 1) * p <= len(keys):
                k += 1
            if k >= o["min_rounds"] and any(s and s[0] == "call" for s, _ in keys[i:i + p]) and i + k * p < len(rounds):
                drop.update(x for _, _, idx in rounds[i + p:i + k * p] for x in idx)
                i += k * p
                break
        else:
            i += 1
    return drop
