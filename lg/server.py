"""The middle-man: an OpenAI-style server in front of the engine that cuts loops and sends a repaired reply."""
from __future__ import annotations

import collections
import hmac
import http.client
import json
import select
import socket
import sys
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__
from .config import DOCKER, Config, section
from .detect import Loop, StreamDetector, text_of
from .pipeline import Disagreed, Memory, Recovery, loop_before_sending, with_text
from .upstream import ChatStream, Reply, UpstreamError, connect

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
       "host", "content-length", "accept-encoding"}
LOCAL = {"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"}


def docker_gateway() -> set:
    """Inside a container, the address the host's own connections to a published port come from."""
    if not DOCKER:
        return set()
    try:
        routes = [line.split() for line in Path("/proc/net/route").read_text().splitlines()[1:]]
        return {socket.inet_ntoa(bytes.fromhex(r[2])[::-1]) for r in routes if r[1] == "00000000"}
    except (OSError, ValueError, IndexError):
        return set()


GAVE_UP = "[loopguard] The reply was stuck in a loop and no fix worked. Shorten the conversation (/compress) or rephrase the request."


class ClientGone(Exception):
    pass


class CutNow(Exception):
    """The Fix now button was pressed while this reply was streaming."""


class App:
    def __init__(self, config: Config):
        self.config, self.memory = config, Memory()
        self.lock = threading.Lock()
        self.active: dict = {}
        self.armed = False
        self.started = time.time()
        self.events: collections.deque = collections.deque(maxlen=10000)
        self.log_path = config.path.parent / "events.jsonl"
        self._engine = (0.0, {})

    def record(self, event: dict, o: dict):
        with self.lock:
            self.events.appendleft(event)
            while len(self.events) > o["log.keep_events"]:
                self.events.pop()
            if o["log.save_file"]:
                try:
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(event, ensure_ascii=False) + "\n")
                except OSError as e:
                    print(f"[loopguard] cannot write {self.log_path}: {e}", file=sys.stderr)

    def take_armed(self, body: dict) -> bool:
        """The button also works between replies. Side requests (titles, suggestions) must not use it up."""
        with self.lock:
            if self.armed and (body.get("tools") or len(body["messages"]) > 2):
                self.armed = False
                return True
            return False

    def fix_now(self) -> dict:
        with self.lock:
            live = [a for a in self.active.values() if a["phase"] == "streaming"]
            for a in live:
                a["cut"] = True
            self.armed = not live
            return {"cut": len(live), "armed": self.armed}

    def engine(self, o: dict) -> dict:
        """Is the engine there, and which model does it serve? Asked at most every 5 seconds."""
        at, known = self._engine
        if time.time() - at > 5 or known.get("url") != o["server.upstream"]:
            known = {"url": o["server.upstream"], "ok": False, "model": ""}
            try:
                conn, path = connect(o["server.upstream"], 2)
                key = o["server.upstream_api_key"]
                conn.request("GET", path + "/models", headers={"Authorization": f"Bearer {key}"} if key else {})
                r = conn.getresponse()
                data = r.read(1 << 20)
                known["ok"] = r.status == 200
                known["model"] = json.loads(data)["data"][0]["id"] if r.status == 200 else f"answered {r.status}"
                conn.close()
            except Exception as e:                   # anything here just means "not reachable" on the page
                known["model"] = known["model"] or str(e) or type(e).__name__
            self._engine = (time.time(), known)
        return known

    def status(self) -> dict:
        o = self.config.snapshot()
        with self.lock:
            active = [{k: a[k] for k in ("id", "model", "phase", "chars", "tail")} | {"seconds": round(time.time() - a["began"])}
                      for a in self.active.values()]
            events, armed = list(self.events), self.armed
        return {"version": __version__, "enabled": o["trigger.enabled"], "engine": self.engine(o), "armed": armed, "active": active,
                "events": events, "problems": self.config.fixed_problems + self.config.problems, "uptime": round(time.time() - self.started)}


class Out:
    """Writes one chat reply to the client, streamed or whole."""

    def __init__(self, handler: "Handler", o: dict, body: dict):
        self.h, self.o, self.stream = handler, o, bool(body.get("stream"))
        self.meta = {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "created": int(time.time()), "model": body.get("model") or ""}
        self.named = False                           # True once the ids are the engine's own
        self.usage_wanted = bool((body.get("stream_options") or {}).get("include_usage"))
        self.started = False
        self.sent = {"reasoning_content": "", "content": ""}
        self.held: list = []
        self.wrote = time.monotonic()

    def write(self, data: bytes):
        try:
            if not self.started:
                self.started = True
                self.h.send_response(200)
                self.h.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.h.send_header("Cache-Control", "no-cache")
                self.h.send_header("X-Accel-Buffering", "no")
                self.h.send_header("Transfer-Encoding", "chunked")
                self.h.end_headers()
            self.h.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        except OSError:
            raise ClientGone()
        self.wrote = time.monotonic()

    def event(self, chunk: dict):
        self.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8", "surrogatepass") + b"\n\n")

    def delta(self, delta: dict, finish=None, **extra):
        for k in self.sent:
            self.sent[k] += delta.get(k) or ""
        self.event({**self.meta, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})

    def beat(self):
        """Keeps the client from timing out, and notices when it left."""
        if self.stream and time.monotonic() - self.wrote > self.o["server.keepalive_s"]:
            self.delta({})
        try:
            if select.select([self.h.connection], [], [], 0)[0] and self.h.connection.recv(1, socket.MSG_PEEK) == b"":
                raise ClientGone()
        except (OSError, ValueError):
            raise ClientGone()

    def note(self, text: str):
        where = self.o["output.progress"]
        if self.stream and where != "off":
            self.delta({"reasoning_content" if where == "reasoning" else "content": f"\n[loopguard] {text}\n"})
        else:
            self.beat()

    def forward(self, chunk: dict, reply: Reply):
        """Passes on the engine's own chunk. Tool calls wait until the reply ends, so a looping one can still be dropped."""
        if not self.named and reply.meta:
            self.meta.update(reply.meta)
            self.named = True
        choices = chunk.get("choices") or []
        if not choices and not self.usage_wanted and chunk.get("usage"):
            return                                   # asked for by this server, not by the client
        choice = choices[0] if choices else {}
        d = choice.get("delta") or {}
        if d.get("tool_calls"):
            self.held.append({**chunk, "choices": [{**choice, "delta": {"tool_calls": d["tool_calls"]}, "finish_reason": None}]})
            d = {k: v for k, v in d.items() if k != "tool_calls"}
            if not any(d.values()) and not choice.get("finish_reason"):
                return
            chunk = {**chunk, "choices": [{**choice, "delta": d}]}
        if choice.get("finish_reason"):
            self.flush()
            if choice["finish_reason"] == "stop" and reply.calls and self.o["inline.repair_finish_reason"]:
                chunk = {**chunk, "choices": [{**chunk["choices"][0], "finish_reason": "tool_calls"}]}
        self.sent["reasoning_content"] += d.get("reasoning_content") or ""
        self.sent["content"] += d.get("content") or ""
        self.event(chunk)

    def flush(self):
        for chunk in self.held:
            self.event(chunk)
        self.held = []

    def finish(self):
        self.flush()
        self.write(b"data: [DONE]\n\n")
        self.end()

    def end(self):
        try:
            self.h.wfile.write(b"0\r\n\r\n")
        except OSError:
            raise ClientGone()

    def send(self, reply: Reply, prompt_tokens: int):
        """A whole reply: the recovered one, or any reply for a client that does not stream."""
        finish = reply.finish or "stop"
        if reply.calls and finish == "stop" and self.o["inline.repair_finish_reason"]:
            finish = "tool_calls"
        for c in reply.tool_calls:
            c["id"] = c["id"] or "call_" + uuid.uuid4().hex[:24]
        usage = dict(reply.usage or {})
        if usage and prompt_tokens > (usage.get("prompt_tokens") or 0):
            # the fix used a shorter conversation; the client still holds the long one and plans its own compression by this number
            usage["prompt_tokens"] = prompt_tokens
            usage["total_tokens"] = prompt_tokens + (usage.get("completion_tokens") or 0)
        if not self.stream:
            message = reply.message()
            if not self.o["output.show_reasoning"]:
                message.pop("reasoning_content", None)
            return self.h.reply_json(200, {**self.meta, **reply.meta, "object": "chat.completion", **reply.extra, "choices": [
                {"index": 0, "message": message, "finish_reason": finish}], "usage": usage or None})
        for name, text in (("reasoning_content", reply.reasoning if self.o["output.show_reasoning"] else ""), ("content", reply.content)):
            for at in range(0, len(text), 512):
                self.delta({name: text[at:at + 512]})
        for i, c in enumerate(reply.tool_calls):
            self.delta({"tool_calls": [{"index": i, **c}]})
        self.delta({}, finish)
        if usage and self.usage_wanted:
            self.event({**self.meta, "object": "chat.completion.chunk", "choices": [], "usage": usage})
        self.finish()

    def error(self, status: int, message: str, raw: bytes = b"", kind: str = ""):
        if self.started:
            self.event({"error": {"message": message, "type": "server_error", "code": status}})
            self.write(b"data: [DONE]\n\n")
            self.end()
        elif raw:
            self.h.reply(status, raw, kind or "application/json")
        else:
            self.h.reply_json(status, {"error": {"message": message, "type": "server_error", "code": status}})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    app: App

    def log_message(self, *args):
        pass

    def reply(self, status: int, data: bytes, kind: str):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply_json(self, status: int, value):
        self.reply(status, json.dumps(value, ensure_ascii=False).encode("utf-8", "surrogatepass"), "application/json")

    def read_body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            parts = []
            while size := int(self.rfile.readline().split(b";")[0], 16):
                parts.append(self.rfile.read(size))
                self.rfile.readline()
            while self.rfile.readline().strip():
                pass
            return b"".join(parts)
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def handle_any(self):
        path = urlsplit(self.path).path
        try:
            if path == "/loopguard" or path.startswith("/loopguard/"):
                self.control(path[len("/loopguard"):].strip("/"))
            elif self.command == "POST" and path.rstrip("/").endswith("/chat/completions"):
                self.chat()
            else:
                self.passthrough(self.read_body())
        except (ClientGone, BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_HEAD = do_PATCH = handle_any

    # ------------------------------------------------------------ settings page and its API

    def may_control(self) -> bool:
        key, given = self.app.config.snapshot()["server.control_key"], self.headers.get("X-Loopguard-Key") or ""
        if key and hmac.compare_digest(key.encode(), given.encode("utf-8", "replace")):
            return True
        host = urlsplit("//" + (self.headers.get("Host") or "")).hostname      # a page that rebinds its DNS name here still sends that name
        return host in LOCAL and (self.client_address[0] in LOCAL or self.client_address[0] in docker_gateway())

    def control(self, path: str):
        body = self.read_body()
        if self.command == "GET" and path == "":
            return self.reply(200, (Path(__file__).parent / "ui.html").read_bytes(), "text/html; charset=utf-8")
        if not self.may_control():
            return self.reply_json(403, {"error": "Only this computer may open the settings. Set server.control_key to allow others."})
        if self.command == "GET" and path == "api/status":
            return self.reply_json(200, self.app.status())
        if self.command == "GET" and path == "api/config":
            return self.reply_json(200, self.app.config.public())
        if self.command == "GET":
            return self.reply_json(404, {"error": "no such page"})
        if self.headers.get("X-Loopguard") != "1":   # other web pages cannot send this header without permission
            return self.reply_json(403, {"error": "missing X-Loopguard header"})
        try:
            value = json.loads(body or b"{}")
        except ValueError:
            return self.reply_json(400, {"error": "not JSON"})
        if self.command == "PUT" and path == "api/config" and isinstance(value, dict):
            errors = self.app.config.update(value)
            return self.reply_json(400 if errors else 200, {"errors": errors})
        if self.command == "POST" and path == "api/fix":
            return self.reply_json(200, self.app.fix_now())
        if self.command == "POST" and path == "api/disarm":
            self.app.armed = False
            return self.reply_json(200, {"armed": False})
        if self.command == "POST" and path == "api/stop":
            self.reply_json(200, {"stopping": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return None
        return self.reply_json(404, {"error": "no such call"})

    # ------------------------------------------------------------ everything that is not a chat request

    def upstream_headers(self, o: dict) -> dict:
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if o["server.upstream_api_key"]:
            headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            headers["Authorization"] = "Bearer " + o["server.upstream_api_key"]
        return headers

    def passthrough(self, body: bytes):
        o = self.app.config.snapshot()
        conn, base = connect(o["server.upstream"], o["server.connect_timeout_s"])
        path = self.path                             # /v1/x goes to the engine's /v1 wherever that is; /x to its root
        path = base + path[3:] if path.startswith("/v1/") and base else path
        try:
            conn.connect()
            conn.sock.settimeout(o["server.idle_timeout_s"])
            conn.request(self.command, path, body or None, self.upstream_headers(o))
            r = conn.getresponse()
        except (OSError, http.client.HTTPException) as e:
            conn.close()
            return self.reply_json(502, {"error": {"message": f"cannot reach the engine at {o['server.upstream']}: {e}", "type": "server_error"}})
        try:
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP and k.lower() not in ("server", "date"):
                    self.send_header(k, v)
            size = r.getheader("Content-Length")
            bare = self.command == "HEAD" or r.status in (204, 304)
            if size or not bare:
                self.send_header(*(("Content-Length", size) if size else ("Transfer-Encoding", "chunked")))
            self.end_headers()
            while not bare and (data := r.read1(65536)):
                self.wfile.write(data if size else b"%x\r\n%s\r\n" % (len(data), data))
            if not size and not bare:
                self.wfile.write(b"0\r\n\r\n")
        finally:
            r.close()                                # both, or the engine may not notice that the client left
            conn.close()

    # ------------------------------------------------------------ chat requests

    def chat(self):
        raw, app = self.read_body(), self.app
        o = app.config.snapshot()
        try:
            body = json.loads(raw)
            messages = body["messages"]
            assert isinstance(messages, list) and all(isinstance(m, dict) for m in messages)
        except (ValueError, KeyError, TypeError, AssertionError):
            return self.passthrough(raw)             # the engine explains what is wrong with it
        for k, v in o["request.extra_body"].items():
            body[k] = {**body[k], **v} if isinstance(v, dict) and isinstance(body.get(k), dict) else v
        marker = o["trigger.marker"]
        asked = False
        for m in reversed(messages):                 # only the turn being sent now: the text stays in the history afterwards
            if m.get("role") != "user":
                break
            asked = asked or marker in text_of(m)
        messages = [with_text(m, text_of(m).replace(marker, "").strip()) if m.get("role") == "user" and marker in text_of(m) else m
                    for m in messages]
        body["messages"] = messages
        if not o["trigger.enabled"] or (body.get("n") or 1) > 1 or body.get("logprobs"):
            return self.passthrough(json.dumps(body, ensure_ascii=False).encode("utf-8", "surrogatepass"))
        manual = (asked or app.take_armed(body)) and o["trigger.manual"]
        body["messages"] = messages = app.memory.clean(messages, o)
        out = Out(self, o, body)
        entry = {"id": uuid.uuid4().hex[:8], "model": body.get("model") or "", "phase": "checking", "chars": 0, "tail": "", "cut": False,
                 "began": time.time()}
        with app.lock:
            app.active[entry["id"]] = entry
        try:
            self.guarded(app, o, body, out, entry, manual)
        except UpstreamError as e:
            out.error(e.status, str(e), e.body, e.content_type)
        except Disagreed as e:
            out.error(502, str(e))
        finally:
            with app.lock:
                app.active.pop(entry["id"], None)

    def guarded(self, app: App, o: dict, body: dict, out: Out, entry: dict, manual: bool):
        headers = {k: v for k, v in self.upstream_headers(o).items() if k.lower() not in ("content-type", "accept")}
        original = {k: v for k, v in body.items() if k != "stream"}
        chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in body["messages"]) + len(json.dumps(body.get("tools") or ""))
        tokens = int(chars / o["server.chars_per_token"])

        def fix(loop: Loop, partial: Reply | None) -> Reply | None:
            entry["phase"] = "fixing"
            began, before = time.time(), dict(out.sent)
            out.note("fixing, as you asked" if loop.kind == "manual" else "loop found: " + loop.describe())
            run = Recovery(o, original, headers, loop, app.memory, partial, out.beat, out.note)
            result, name = None, None
            try:
                name, result = run.run()
            finally:
                app.record({"id": uuid.uuid4().hex[:8], "time": datetime.now().astimezone().isoformat(timespec="seconds"), "model": entry["model"],
                            "trigger": "you asked" if loop.kind == "manual" else "before sending" if partial is None else "while streaming",
                            "kind": loop.kind, "where": loop.where, "loop": loop.describe() if loop.kind != "manual" else "You asked for a fix" + (f": {loop.unit[:160]}" if loop.unit else ""), "steps": run.steps, "culprit": run.culprit,
                            "result": name or "none", "seconds": round(time.time() - began, 1)}, o)
            if result and out.stream:
                if partial and out.sent["content"].strip():
                    out.delta({"content": o["output.notice"]})
                clean = dict(before)
                if partial:
                    clean = {"reasoning_content": partial.reasoning, "content": partial.content if before["content"] else ""}
                    if loop.where == "content" and loop.kind != "manual":
                        clean["content"] = clean["content"][:loop.start]
                    if result.reasoning.strip() and o["output.show_reasoning"]:
                        clean["reasoning_content"] = ""      # keep only the new reply's thinking: any tail of the old one invites the loop back
                    elif loop.where == "reasoning" and loop.kind != "manual":
                        clean["reasoning_content"] = clean["reasoning_content"][:loop.start]
                with app.memory.lock:
                    for name_, sent in out.sent.items():
                        if sent.strip() and sent != clean[name_]:
                            app.memory.cuts.append((name_, sent, clean[name_]))
            return result

        loop = loop_before_sending(body["messages"], o, manual)
        if loop and (reply := fix(loop, None)):
            return out.send(reply, tokens)

        entry["phase"] = "streaming"                 # no loop yet, or nothing worked: let the engine answer as usual

        def tick():
            out.beat()
            if entry["cut"]:
                raise CutNow()
        reply, detector, hold, waiting = Reply(), StreamDetector(section(o, "detect")), o["output.midstream"] == "hold", []
        limit, loop = o["detect.max_thinking_chars"], None
        request = {**original, "stream_options": {**(body.get("stream_options") or {}), "include_usage": True}}
        source = iter(ChatStream(o["server.upstream"], request, headers, o["server.connect_timeout_s"], o["server.idle_timeout_s"], tick))
        try:
            for chunk in source:
                if chunk is None:
                    continue
                for where, piece, index in reply.add(chunk):
                    entry["chars"] += len(piece)
                    entry["tail"] = (entry["tail"] + piece)[-200:]
                    if o["trigger.live"] and not loop:
                        loop = detector.feed(where, piece, index)
                        if not loop and limit and where == "reasoning" and len(reply.reasoning) > limit:
                            loop = Loop("long", where, f"{limit} characters of thinking without an answer", 1, limit)
                if loop:
                    break
                if hold:
                    waiting.append(chunk)
                elif out.stream:
                    out.forward(chunk, reply)
        except CutNow:
            loop = Loop("manual", "reasoning" if not reply.content else "content")
        finally:
            source.close()
        if not loop:
            if not out.stream:
                return out.send(reply, 0)
            for chunk in waiting:
                out.forward(chunk, reply)
            return out.finish()
        out.held = []
        fixed = fix(loop, reply)
        if fixed:
            return out.send(fixed, tokens)
        if o["output.on_failure"] == "error":
            return out.error(502, GAVE_UP)
        end = Reply()
        end.finish = "stop"
        if not out.stream:
            end.reasoning, end.content = reply.reasoning, reply.content
            key = "reasoning" if loop.where == "reasoning" else "content"
            if loop.kind != "manual":
                setattr(end, key, getattr(end, key)[:loop.start])
        if not (out.sent["content"] if out.stream else end.content).strip():
            end.content = GAVE_UP
        return out.send(end, 0)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):
            super().handle_error(request, client_address)


def make_server(config: Config, host: str | None = None, port: int | None = None) -> Server:
    o = config.snapshot()
    host = o["server.host"] if host is None else host
    handler = type("BoundHandler", (Handler,), {"app": App(config)})
    cls = type("Server6", (Server,), {"address_family": socket.AF_INET6}) if ":" in host else Server
    server = cls((host, o["server.port"] if port is None else port), handler)
    server.app = handler.app
    return server
