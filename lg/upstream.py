"""One streaming chat request to an OpenAI-style server. Standard library only."""
from __future__ import annotations

import http.client
import json
import queue
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit


class UpstreamError(Exception):
    def __init__(self, message: str, status: int = 502, body: bytes = b"", content_type: str = "application/json"):
        super().__init__(message)
        self.status, self.body, self.content_type = status, body, content_type


class Stopped(Exception):
    """The caller's `tick` asked for the request to end (the client left, or Fix now was pressed)."""


def connect(base_url: str, timeout: float):
    u = urlsplit(base_url)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    kw = {"context": ssl.create_default_context()} if u.scheme == "https" else {}
    return cls(u.hostname, u.port, timeout=timeout, **kw), u.path.rstrip("/")


class ChatStream:
    """Iterate to get the reply's chunks as dicts, and None for a sign of life without data.

    The socket is read on its own thread, so `tick` runs about once a second even while the engine is silent
    (reading a long prompt); an exception raised by `tick` closes the connection, which makes the engine stop."""

    def __init__(self, base_url: str, body: dict, headers: dict, connect_timeout: float, idle_timeout: float, tick=None):
        self.idle, self.tick = idle_timeout, tick or (lambda: None)
        self.q: queue.Queue = queue.Queue(maxsize=1000)
        self.closed = False
        self.sock = None
        self.args = (base_url, json.dumps({**body, "stream": True}, ensure_ascii=False).encode("utf-8", "surrogatepass"),
                     {"Content-Type": "application/json", "Accept": "text/event-stream", **headers}, connect_timeout)
        threading.Thread(target=self._read, daemon=True).start()

    def _put(self, item):
        while not self.closed:
            try:
                return self.q.put(item, timeout=1)
            except queue.Full:
                pass

    def _read(self):
        base_url, data, headers, timeout = self.args
        conn = resp = None
        try:
            conn, path = connect(base_url, timeout)
            conn.connect()
            self.sock = conn.sock
            conn.sock.settimeout(None)
            conn.request("POST", path + "/chat/completions", data, headers)
            resp = conn.getresponse()
            kind = resp.getheader("Content-Type") or ""
            if resp.status != 200 or "event-stream" not in kind:
                raw = resp.read(1 << 20)
                raise UpstreamError(f"the engine answered {resp.status}", resp.status if resp.status >= 400 else 502, raw, kind)
            parts: list[str] = []
            while not self.closed:
                line = resp.readline()
                if not line:
                    break
                line = line.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("data:"):
                    parts.append(line[5:].lstrip(" "))
                elif line.startswith(":"):
                    self._put(("beat", None))
                elif not line and parts:
                    text, parts = "\n".join(parts), []
                    if text == "[DONE]":
                        break
                    self._put(("chunk", json.loads(text)))
            self._put(("end", None))
        except UpstreamError as e:
            self._put(("error", e))
        except Exception as e:                       # a refused connection, a reset, a broken chunk
            self._put(("error", UpstreamError(f"cannot reach the engine at {base_url}: {e or type(e).__name__}")))
        finally:
            # Close the socket itself, not only one direction: with a full buffer and an open socket the engine's write
            # would block forever instead of failing, and it would never stop generating.
            if resp:
                resp.close()
            if conn:
                conn.close()

    def __iter__(self):
        quiet = time.monotonic()
        try:
            while True:
                self.tick()
                try:
                    kind, value = self.q.get(timeout=1)
                except queue.Empty:
                    if time.monotonic() - quiet > self.idle:
                        raise UpstreamError(f"the engine sent nothing for {self.idle} s", 504)
                    continue
                quiet = time.monotonic()
                if kind == "error":
                    raise value
                if kind == "end":
                    return
                if value and value.get("error"):
                    err = value["error"]
                    raise UpstreamError(str(err.get("message") if isinstance(err, dict) else err), 502,
                                        json.dumps({"error": err}).encode())
                yield value
        finally:
            self.close()

    def close(self):
        self.closed = True
        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Reply:
    """A reply put together from its chunks."""

    def __init__(self):
        self.content = self.reasoning = ""
        self.calls: dict = {}
        self.finish = None
        self.usage = None
        self.meta: dict = {}
        self.extra: dict = {}                        # fields beyond OpenAI's, such as the engine's timings
        self.loop = None

    def add(self, chunk: dict) -> list:
        """Merges one chunk. Returns the new pieces as (where, text, tool index)."""
        pieces = []
        for k in ("id", "model", "created"):
            if chunk.get(k) and k not in self.meta:
                self.meta[k] = chunk[k]
        self.extra.update((k, v) for k, v in chunk.items() if k not in ("id", "model", "created", "object", "choices", "usage"))
        self.usage = chunk.get("usage") or self.usage
        for choice in chunk.get("choices") or []:
            d = choice.get("delta") or {}
            r = d.get("reasoning_content") or d.get("reasoning")
            if isinstance(r, str) and r:
                self.reasoning += r
                pieces.append(("reasoning", r, 0))
            if d.get("content"):
                self.content += d["content"]
                pieces.append(("content", d["content"], 0))
            for tc in d.get("tool_calls") or []:
                i = tc.get("index", len(self.calls))
                call = self.calls.setdefault(i, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                call["id"] = call["id"] or tc.get("id")
                fn = tc.get("function") or {}
                call["function"]["name"] += fn.get("name") or ""
                if fn.get("arguments"):
                    call["function"]["arguments"] += fn["arguments"]
                    pieces.append(("tool_args", fn["arguments"], i))
            self.finish = choice.get("finish_reason") or self.finish
        return pieces

    @property
    def tool_calls(self) -> list:
        return [self.calls[i] for i in sorted(self.calls)]

    def message(self) -> dict:
        m = {"role": "assistant", "content": self.content or (None if self.calls else "")}
        if self.reasoning:
            m["reasoning_content"] = self.reasoning
        if self.calls:
            m["tool_calls"] = self.tool_calls
        return m
