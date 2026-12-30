"""An OpenAI-style server whose model misbehaves on purpose. It loops forever while POISON is in its context."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

POISON = "import unicollapse  # placeholder ¡¡"
LOOP = "Wait, let me check the import again. I should check the import again before I go on. "


def text_of(m):
    c = m.get("content")
    return "\n".join(p.get("text", "") for p in c) if isinstance(c, list) else c or ""


class Engine:
    """answer(body) -> list or generator of deltas; set `script` to override it per test."""

    def __init__(self):
        self.requests, self.hangups, self.lock = [], 0, threading.Lock()
        self.agree = [{"agree": True, "score": 90, "reason": "fits"}]
        self.brief = "Goal: fix grader.py. State: tests fail. Next: write the import correctly."
        self.script = None
        self.status = 200
        self.delay = 0.0
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                data = json.dumps({"object": "list", "data": [{"id": "fake"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.requests.append(body)
                if outer.status != 200:
                    data = b'{"error": {"message": "context too long", "code": "context_length_exceeded"}}'
                    self.send_response(outer.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    finish, n = "stop", 0
                    for d in outer.answer(body):
                        if "tool_calls" in d:
                            finish = d.pop("finish", "tool_calls")
                        self.send({"index": 0, "delta": d, "finish_reason": None})
                        n += 1
                        if outer.delay:
                            time.sleep(outer.delay)
                    self.send({"index": 0, "delta": {}, "finish_reason": finish})
                    if (body.get("stream_options") or {}).get("include_usage"):
                        self.send(None, usage={"prompt_tokens": 10, "completion_tokens": n, "total_tokens": 10 + n})
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    with outer.lock:
                        outer.hangups += 1

            def send(self, choice, **extra):
                chunk = {"id": "chatcmpl-engine", "object": "chat.completion.chunk", "created": 1, "model": "fake",
                         "choices": [choice] if choice else [], **extra}
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.http.daemon_threads = True
        self.http.handle_error = lambda *a: None
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"

    def stage(self, body):
        last = text_of(body["messages"][-1])
        for name, mark in (("distill", "hand-over brief"), ("validator", '{"looping"'), ("verify", '{"agree"'), ("rewrite", "makes an AI model repeat"),
                           ("one-shot", "<brief>"), ("inline", "[loopguard] You are repeating")):
            if mark in last:
                return name
        return "main"

    def stages(self):
        return [self.stage(b) for b in self.requests]

    def answer(self, body):
        stage = self.stage(body)
        if self.script and (out := self.script(stage, body)) is not None:
            return out
        if stage == "distill":
            return [{"content": self.brief}]
        if stage == "validator":
            return [{"content": '{"looping": false, "reason": "moves on"}'}]
        if stage == "verify":
            verdict = self.agree.pop(0) if len(self.agree) > 1 else self.agree[0]
            return [{"content": "Sure. " + json.dumps(verdict)}]
        if stage == "rewrite":
            return [{"content": "The import name was mistyped."}]
        if any(POISON in text_of(m) for m in body["messages"]):
            return self.forever()
        return [{"reasoning_content": "Clear. "}, {"content": "Done: "}, {"content": "import unicodedata"}]

    @staticmethod
    def forever(kind="reasoning_content", text=LOOP, lead="I will fix the file. "):
        yield {kind: lead}
        while True:
            for at in range(0, len(text), 20):
                yield {kind: text[at:at + 20]}
