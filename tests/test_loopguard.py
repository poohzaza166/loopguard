"""python3 -m unittest discover -s tests"""
import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fake_engine import LOOP, POISON, Engine, text_of  # noqa: E402
from lg.config import MASK, Config  # noqa: E402
from lg import server  # noqa: E402
from lg.detect import StreamDetector, history_loop, repeated_rounds, trim_short_repeats  # noqa: E402
from lg.config import section  # noqa: E402
from lg.server import make_server  # noqa: E402

FILLER = "The planner reads the rubric file and hands each question to the grader in turn, then writes a short report. "


def call(name, args, id_="c1"):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def result(text, id_="c1"):
    return {"role": "tool", "tool_call_id": id_, "content": text}


def talk(poison_at=None, n=8):
    """A long agent conversation; the poison sits inside the tool result of round `poison_at`."""
    out = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Fix grader.py so the tests pass."}]
    for i in range(n):
        out += [call("read_file", {"path": f"f{i}.py"}, f"c{i}"),
                result((FILLER * 6) + (f"\nline before\n{POISON}\nline after\n" if i == poison_at else "\n") + FILLER * 6, f"c{i}")]
    return out


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.engine = Engine()
        self.config = Config(Path(self.dir.name) / "config.json")
        self.set(**{"server.upstream": self.engine.url})
        self.server = make_server(self.config, "127.0.0.1", 0)
        self.app, self.port = self.server.app, self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.engine.http.shutdown()
        self.engine.http.server_close()
        self.dir.cleanup()

    def set(self, **changes):
        self.assertEqual(self.config.update(changes), {})

    def request(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def chat(self, messages, stream=True, **extra):
        status, data = self.request("POST", "/v1/chat/completions", {"model": "fake", "messages": messages, "stream": stream, **extra})
        if not stream or status != 200:
            return status, json.loads(data)
        chunks = [json.loads(x[6:]) for x in data.decode().split("\n\n") if x.startswith("data: {")]
        self.assertTrue(data.endswith(b"data: [DONE]\n\n"))
        out = {"content": "", "reasoning": "", "calls": {}, "finish": None, "usage": None, "error": None, "ids": {c.get("id") for c in chunks if "id" in c}}
        for c in chunks:
            out["error"] = c.get("error") or out["error"]
            out["usage"] = c.get("usage") or out["usage"]
            for ch in c.get("choices") or []:
                self.assertIsNone(out["finish"], "nothing may follow the finish chunk")
                d = ch["delta"]
                out["content"] += d.get("content") or ""
                out["reasoning"] += d.get("reasoning_content") or ""
                for t in d.get("tool_calls") or []:
                    f = out["calls"].setdefault(t["index"], {"name": "", "arguments": ""})
                    f["name"] += t["function"].get("name") or ""
                    f["arguments"] += t["function"].get("arguments") or ""
                out["finish"] = ch["finish_reason"]
        return status, out

    def event(self):
        return self.app.events[0]

    def soon(self, condition, message=None):
        """The engine and the proxy notice a closed connection a moment apart."""
        for _ in range(200):
            if condition():
                return
            time.sleep(0.05)
        self.fail(message or "did not happen within 10 s")


class Streaming(Base):
    def test_a_normal_reply_passes_through(self):
        status, r = self.chat(talk(), stream_options={"include_usage": True})
        self.assertEqual((status, r["content"], r["reasoning"], r["finish"]), (200, "Done: import unicodedata", "Clear. ", "stop"))
        self.assertEqual(r["usage"]["completion_tokens"], 3)
        self.assertEqual(r["ids"], {"chatcmpl-engine"})
        self.assertEqual(len(self.engine.requests), 1)
        self.assertEqual(self.engine.requests[0]["messages"], talk())
        self.assertFalse(self.app.events)

    def test_usage_is_only_sent_when_asked_for(self):
        self.assertIsNone(self.chat(talk())[1]["usage"])

    def test_live_loop_is_cut_and_distilled(self):
        self.set(**{"strategy.order": "distill"})
        messages = talk(3)
        status, r = self.chat(messages, stream_options={"include_usage": True})
        self.assertTrue(r["content"].endswith("Done: import unicodedata"))
        self.assertEqual((r["finish"], r["ids"]), ("stop", {"chatcmpl-engine"}))
        self.assertLess(r["reasoning"].count("Wait, let me check"), 8)
        self.assertEqual(self.engine.stages(), ["main", "distill", "one-shot", "verify"])
        self.soon(lambda: self.engine.hangups == 1, "the looping generation must be stopped at the engine")
        one_shot = self.engine.requests[2]["messages"]
        self.assertEqual(one_shot[0], messages[0])
        self.assertIn("Fix grader.py so the tests pass.", one_shot[1]["content"])
        self.assertIn(self.engine.brief, one_shot[1]["content"])
        self.assertEqual(self.engine.requests[3]["messages"][:-1], messages, "the agreement check replays the old context")
        self.assertGreater(r["usage"]["prompt_tokens"], 1000, "the client must still see the size of its own conversation")
        self.assertEqual((self.event()["result"], self.event()["trigger"]), ("distill", "while streaming"))
        # the client now sends the cut text back: the loop must be gone from it, the good part must not
        self.chat(messages + [{"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning"]}, {"role": "user", "content": "go on"}])
        m = next(b for b in self.engine.requests if self.engine.stage(b) == "main" and len(b["messages"]) > len(messages))["messages"][len(messages)]
        self.assertEqual(m["reasoning_content"].strip(), "Clear.", "only the new reply's thinking may stay")
        self.assertEqual(m["content"], "Done: import unicodedata")

    def test_loop_in_the_answer_shows_the_notice(self):
        self.engine.script = lambda stage, body: self.engine.forever("content") if stage == "main" else None
        self.set(**{"strategy.order": "distill", "output.progress": "off"})
        r = self.chat(talk())[1]
        first, _, last = r["content"].partition("[loop cut here, continuing with a fresh answer]")
        self.assertIn("I will fix the file.", first)
        self.assertEqual(last.strip(), "Done: import unicodedata")

    def test_hold_mode_never_shows_the_loop(self):
        self.engine.script = lambda stage, body: self.engine.forever("content") if stage == "main" else None
        self.set(**{"strategy.order": "distill", "output.midstream": "hold", "output.progress": "off"})
        self.assertEqual(self.chat(talk())[1]["content"], "Done: import unicodedata")
        self.engine.script = None
        self.assertEqual(self.chat(talk())[1]["content"], "Done: import unicodedata")

    def test_a_looping_tool_call_never_reaches_the_client(self):
        def script(stage, body):
            if stage == "main":
                def gen():
                    yield {"content": "Writing it."}
                    yield {"tool_calls": [{"index": 0, "id": "x", "function": {"name": "write_file", "arguments": '{"content": "'}}]}
                    while True:
                        yield {"tool_calls": [{"index": 0, "function": {"arguments": "result.append(value); "}}]}
                return gen()
        self.engine.script = script
        r = self.chat(talk())[1]
        self.assertEqual((r["calls"], r["finish"]), ({}, "stop"))

    def test_tool_calls_pass_and_a_wrong_finish_reason_is_corrected(self):
        self.engine.script = lambda s, b: [{"tool_calls": [{"index": 0, "id": "x", "function": {"name": "ls", "arguments": '{"p":'}}], "finish": "stop"},
                                           {"tool_calls": [{"index": 0, "function": {"arguments": ' 1}'}}], "finish": "stop"}]
        r = self.chat(talk())[1]
        self.assertEqual((r["calls"], r["finish"]), ({0: {"name": "ls", "arguments": '{"p": 1}'}}, "tool_calls"))
        m = self.chat(talk(), stream=False)[1]["choices"][0]
        self.assertEqual((m["finish_reason"], m["message"]["tool_calls"][0]["function"]["arguments"]), ("tool_calls", '{"p": 1}'))

    def test_a_client_that_does_not_stream(self):
        status, r = self.chat(talk(2), stream=False)
        self.assertEqual((status, r["object"], r["choices"][0]["message"]["content"]), (200, "chat.completion", "Done: import unicodedata"))

    def test_the_engine_stops_when_the_client_leaves(self):
        self.engine.script = lambda s, b: ({"content": f"word{i} "} for i in range(10**9))
        self.engine.delay = 0.002
        body = json.dumps({"model": "fake", "stream": True, "messages": talk()}).encode()
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        s.recv(4096)
        s.close()
        self.soon(lambda: self.engine.hangups == 1 and not self.app.active)

    def test_engine_errors_keep_their_status_and_text(self):
        self.engine.status = 400
        status, r = self.chat(talk())
        self.assertEqual((status, r["error"]["code"]), (400, "context_length_exceeded"))
        self.set(**{"server.upstream": "http://127.0.0.1:9/v1"})
        self.assertEqual(self.chat(talk())[0], 502)
        self.assertEqual(self.request("GET", "/v1/models")[0], 502)

    def test_other_paths_go_straight_through(self):
        self.assertEqual(json.loads(self.request("GET", "/v1/models")[1])["data"][0]["id"], "fake")

    def test_off_means_untouched(self):
        self.set(**{"trigger.enabled": False})
        self.engine.script = lambda s, b: [{"content": LOOP}] * 40
        self.assertEqual(self.chat(talk())[1]["content"], LOOP * 40)
        self.assertEqual(len(self.engine.requests), 1)


class BeforeSending(Base):
    def stuck(self, n=4):
        m = talk(n=2)
        for i in range(n):
            m += [call("read_file", {"path": "grader.py"}, f"r{i}"), result("def grade(): ...  # RESULT", f"r{i}")]
        return m

    def test_repeated_call_is_fixed_with_the_result_in_front(self):
        r = self.chat(self.stuck())[1]
        self.assertTrue(r["content"].endswith("Done: import unicodedata"))
        self.assertEqual(self.engine.stages(), ["inline", "verify"])
        sent = self.engine.requests[0]["messages"]
        self.assertEqual(sum(1 for m in sent if m.get("tool_calls") and "grader.py" in str(m)), 1)
        self.assertIn("<tool-result>\ndef grade(): ...  # RESULT", sent[-1]["content"])
        self.assertEqual(self.event()["trigger"], "before sending")

    def test_the_note_shows_the_real_result_not_wasted_call(self):
        m = talk(n=2) + [call("read_file", {"path": "g.py"}, "a"), result("def grade(): THE REAL CONTENT", "a")]
        for i in range(3):
            m += [call("read_file", {"path": "g.py"}, f"r{i}"), result("Wasted call", f"r{i}")]
        self.chat(m)
        self.assertIn("THE REAL CONTENT", text_of(self.engine.requests[0]["messages"][-1]))

    def test_the_same_call_again_is_not_accepted_as_a_fix(self):
        again = [{"tool_calls": [{"index": 0, "id": "z", "function": {"name": "read_file", "arguments": '{"path":"grader.py"}'}}]}]
        self.engine.script = lambda stage, b: again if stage == "inline" else None
        self.chat(self.stuck())
        self.assertEqual(self.engine.stages(), ["inline", "distill", "one-shot", "verify"])
        self.assertIn("made the same call again", self.event()["steps"][0]["detail"])

    def test_when_nothing_works_the_request_goes_out_unchanged(self):
        again = [{"tool_calls": [{"index": 0, "id": "z", "function": {"name": "read_file", "arguments": '{"path":"grader.py"}'}}]}]
        self.engine.script = lambda stage, b: again if stage in ("inline", "one-shot", "main") else None
        r = self.chat(self.stuck())[1]
        self.assertEqual((r["calls"][0]["name"], r["finish"]), ("read_file", "tool_calls"))
        self.assertEqual(self.engine.requests[-1]["messages"], self.stuck())
        self.assertEqual(self.event()["result"], "none")

    def test_polling_with_changing_results_is_left_alone(self):
        m = talk(n=1)
        for i in range(8):
            m += [call("job_status", {}, f"r{i}"), result(f"running, {i * 10}%", f"r{i}")]
        self.chat(m)
        self.assertEqual(self.engine.stages(), ["main"])

    def test_shapes_of_history_loops(self):
        o = section(self.config.snapshot(), "history")
        a, b, c = [call("a", {})] + [result("1")], [call("b", {"x": 1})] + [result("2")], [call("c", {})] + [result("3")]
        self.assertIsNone(history_loop(a + b + a + b, o))
        self.assertEqual(history_loop(a + b + a + b + a + b, o).repeats, 3)
        self.assertEqual(history_loop(a + b + a + c + a + c + b + a, o).repeats, 4)
        errors = [x for i in range(5) for x in (call("edit", {"old": f"try {i}"}), result("Error: old_string not found"))]
        self.assertEqual(history_loop(errors, o).kind, "error")
        self.assertIsNone(history_loop(errors[:-2], o))
        fine = [x for i in range(9) for x in (call("write", {"path": f"{i}"}), result("ok"))]
        self.assertIsNone(history_loop(fine, o))
        self.assertIsNone(history_loop([{"role": "assistant", "content": "Done."}, {"role": "user", "content": "next"}] * 5, o))
        self.assertIsNotNone(history_loop([{"role": "assistant", "content": "I will do it now."}, {"role": "user", "content": "go"}] * 3, o))


class Restore(Base):
    def setUp(self):
        super().setUp()
        self.set(**{"strategy.order": "restore", "restore.max_probes": 40})

    def check_culprit(self, messages, at):
        r = self.chat(messages)[1]
        self.assertTrue(r["content"].endswith("Done: import unicodedata"), r)
        c = self.event()["culprit"]
        self.assertEqual(c["message"], at)
        self.assertTrue(set(c["text"].split()) & set(POISON.split()), c["text"])
        self.assertLess(len(c["text"]), 60, "it must narrow down to the string, not the message")
        self.assertIn("The import name was mistyped.", c["replaced_with"])
        return c

    def test_finds_a_recent_cause_within_the_default_budget(self):
        self.assertLess(self.check_culprit(talk(7), 17)["test_replies"], 16)

    def test_finds_a_cause_far_back(self):
        self.check_culprit(talk(0, n=20), 3)

    def test_halving_finds_it_too(self):
        self.set(**{"restore.search": "halves"})
        self.check_culprit(talk(5), 13)

    def test_finds_it_in_the_users_own_message(self):
        m = talk(n=3)
        m[1]["content"] = FILLER * 5 + POISON + " " + FILLER * 5
        self.check_culprit(m, 1)

    def test_copies_in_later_messages_are_changed_too(self):
        m = talk(2)
        m[11] = result(FILLER * 3 + POISON, "c4")
        r = self.chat(m)[1]
        self.assertTrue(r["content"].endswith("Done: import unicodedata"))
        self.assertGreater(self.event()["culprit"]["newer_messages_dropped"], 0)

    def test_the_change_is_applied_to_later_requests(self):
        m = talk(7)
        self.chat(m)
        n = len(self.engine.requests)
        r = self.chat(m + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}])[1]
        self.assertEqual(r["content"], "Done: import unicodedata")
        self.assertEqual(len(self.engine.requests), n + 1, "no second search")

    def test_test_replies_are_cut_even_if_the_engine_ignores_max_tokens(self):
        # this model never repeats itself word for word, so only the length limit can end it
        def script(stage, body):
            if stage == "main" and any(POISON in text_of(m) for m in body["messages"]) and body.get("seed") is not None:
                return ({"reasoning_content": f"idea{i} number{i * 7} differs{i * 13} "} for i in range(10**9))
            if stage == "validator":
                return [{"content": json.dumps({"looping": "idea" in text_of(body["messages"][-1]), "reason": ""})}]
        self.engine.script = script
        self.set(**{"restore.probe_max_tokens": 64, "restore.probe_seed": 5})
        self.check_culprit(talk(7), 17)

    def test_gives_up_within_the_budget(self):
        self.set(**{"restore.max_probes": 2})
        r = self.chat(talk(0, n=20))[1]
        self.assertIn("no fix worked", r["content"])
        self.assertEqual(r["finish"], "stop")
        self.assertIn("within 2 test replies", self.event()["steps"][0]["detail"])

    def test_error_mode_reports_the_failure(self):
        self.set(**{"restore.max_probes": 2, "output.on_failure": "error"})
        self.assertIn("no fix worked", self.chat(talk(0, n=20))[1]["error"]["message"])


class Agreement(Base):
    def test_a_no_tries_the_next_fix_and_sends_the_best(self):
        self.engine.agree = [{"agree": False, "score": 40, "reason": "lost the plan"}, {"agree": False, "score": 10, "reason": "no"}]
        self.set(**{"strategy.order": "distill, restore", "restore.max_probes": 40})
        self.chat(talk(6))
        e = self.event()
        self.assertEqual([s["name"] for s in e["steps"]], ["distill", "agreement", "restore", "agreement"])
        self.assertEqual(e["result"], "distill")

    def test_send_and_error(self):
        self.engine.agree = [{"agree": False, "score": 5, "reason": "no"}]
        self.set(**{"strategy.order": "distill, restore", "verify.on_disagree": "send"})
        self.assertTrue(self.chat(talk(6))[1]["content"].endswith("unicodedata"))
        self.assertEqual([s["name"] for s in self.event()["steps"]], ["distill", "agreement"])
        self.set(**{"verify.on_disagree": "error"})
        self.assertIn("did not agree", self.chat(talk(6))[1]["error"]["message"])

    def test_off(self):
        self.set(**{"strategy.order": "distill", "verify.enabled": False})
        self.chat(talk(6))
        self.assertEqual(self.engine.stages(), ["main", "distill", "one-shot"])

    def test_a_check_that_loops_on_the_old_context_is_asked_again_as_a_quote(self):
        self.engine.script = lambda stage, b: self.engine.forever() if stage == "verify" and len(b["messages"]) > 1 else None
        self.set(**{"strategy.order": "distill"})
        self.assertTrue(self.chat(talk(6))[1]["content"].endswith("unicodedata"))
        self.assertEqual(self.engine.stages()[-2:], ["verify", "verify"])
        self.assertEqual(self.event()["steps"][-1]["ok"], True)


class Cleaning(Base):
    def last_sent(self, messages):
        self.chat(messages)
        return self.engine.requests[-1]["messages"]

    def test_old_thinking_is_cut_where_a_short_line_comes_back(self):
        good = "The import is wrong. I will change line 4 and run the tests again after that.\n\nLet me run."
        tail = "\n\nOK.\n\nLet me write.\n\nLet me run.\n\nGo.\n\nLet me run."
        m = talk(n=1)
        m[2]["reasoning_content"] = good + tail
        self.assertEqual(self.last_sent(m)[2]["reasoning_content"], good + "\n\nOK.\n\nLet me write.")
        self.set(**{"history.trim_thinking": False})
        self.assertEqual(self.last_sent(m)[2]["reasoning_content"], good + tail)

    def test_ordinary_thinking_is_not_touched(self):
        for text in ("Step one.\nDone.\nStep two.\nDone.", "Read a.py.\n\nRead b.py.\n\n```\nreturn x\n```\n\nNow edit.",
                     "I will first look at how the grader reads its rubric file.\n\n" * 2, "---\n\n---\n\nplan"):
            self.assertEqual(trim_short_repeats(text, 8), text)

    def test_finished_runs_of_the_same_call_are_removed_from_later_requests(self):
        m = talk(n=1)
        for i in range(6):
            m += [call("status", {}, f"s{i}"), result("running", f"s{i}")]
        m += [call("read_file", {"path": "x"}, "x"), result("content", "x")]
        sent = self.last_sent(m)
        self.assertEqual(self.engine.stages(), ["main"])
        self.assertEqual(sum(1 for x in sent if "status" in str(x.get("tool_calls"))), 1)
        ids = [c["id"] for x in sent for c in x.get("tool_calls") or []]
        self.assertEqual(ids, [x["tool_call_id"] for x in sent if x["role"] == "tool"], "every call keeps its own result")
        a, b = [call("a", {}, "1"), result("1", "1")], [call("b", {}, "2"), result("2", "2")]
        o = section(self.config.snapshot(), "history")
        self.assertEqual(sorted(repeated_rounds(a + b + a + b + a + b + [call("c", {})], o)), list(range(4, 12)))
        self.assertEqual(repeated_rounds(a + b + a + b + a + b, o), set(), "a run that is still going is for the fixes")
        self.assertEqual(repeated_rounds(a + a + b, o), set())

    def test_fields_for_every_request(self):
        self.set(**{"request.extra_body": {"temperature": 1.0, "chat_template_kwargs": {"preserve_thinking": False}}})
        self.chat(talk(), temperature=0.2, chat_template_kwargs={"enable_thinking": True})
        self.assertEqual(self.engine.requests[0]["temperature"], 1.0)
        self.assertEqual(self.engine.requests[0]["chat_template_kwargs"], {"enable_thinking": True, "preserve_thinking": False})


class Container(Base):
    def setUp(self):
        self.env = {"LOOPGUARD_VERIFY_ENABLED": "false", "LOOPGUARD_SERVER_CONTROL_KEY": "", "LOOPGUARD_DETECT_MIN_REPEATS": "1", "LOOPGUARD_STRATEGY_MAX_SECONDS": "x"}
        os.environ.update(self.env)
        super().setUp()

    def tearDown(self):
        for k in self.env:
            os.environ.pop(k, None)
        super().tearDown()

    def test_environment_variables_win_and_say_so(self):
        self.assertFalse(self.config.snapshot()["verify.enabled"])
        self.assertEqual(self.config.snapshot()["detect.min_repeats"], 4, "a bad value is ignored")
        self.assertEqual(len(self.config.fixed_problems), 2)
        self.assertIn("LOOPGUARD_VERIFY_ENABLED", self.config.update({"verify.enabled": True})["verify.enabled"])
        self.assertTrue(json.loads(self.config.path.read_text())["verify"]["enabled"], "the file keeps its own value")
        fields = {f["key"]: f for s in self.config.public()["sections"] for f in s["fields"]}
        self.assertEqual((fields["verify.enabled"]["fixed"], fields["verify.enabled"]["value"]), ("LOOPGUARD_VERIFY_ENABLED", False))

    def test_only_the_docker_host_counts_as_this_computer(self):
        gateway, local, server.docker_gateway = server.docker_gateway, server.LOCAL, lambda: {"127.0.0.1"}
        server.LOCAL = {"localhost"}                 # the test client now looks like a remote address
        try:
            self.assertEqual(self.request("GET", "/loopguard/api/status", headers={"Host": "localhost"})[0], 200)
            self.assertEqual(self.request("GET", "/loopguard/api/status", headers={"Host": "evil.example"})[0], 403)
            server.docker_gateway = lambda: {"172.17.0.1"}
            self.assertEqual(self.request("GET", "/loopguard/api/status", headers={"Host": "localhost"})[0], 403)
        finally:
            server.docker_gateway, server.LOCAL = gateway, local


class OnRequest(Base):
    def test_marker_in_the_last_message_only(self):
        m = talk(n=2) + [{"role": "user", "content": "[[loopfix]] keep going"}]
        self.chat(m)
        self.assertEqual(self.engine.stages(), ["distill", "one-shot", "verify"])
        self.assertNotIn("loopfix", json.dumps(self.engine.requests))
        self.chat(m + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "thanks"}])
        self.assertEqual(self.engine.stages()[3:], ["main"])
        self.assertNotIn("loopfix", json.dumps(self.engine.requests))

    def test_button_between_replies_and_not_used_up_by_side_requests(self):
        self.assertEqual(json.loads(self.request("POST", "/loopguard/api/fix", {}, {"X-Loopguard": "1"})[1]), {"cut": 0, "armed": True})
        self.chat([{"role": "user", "content": "make a title"}])
        self.chat(talk(n=2))
        self.chat(talk(n=2))
        self.assertEqual(self.engine.stages(), ["main", "distill", "one-shot", "verify", "main"])

    def test_button_cuts_the_reply_that_is_streaming(self):
        self.engine.script = lambda s, b: ({"content": f"word{i} "} for i in range(10**9)) if s == "main" else None
        self.engine.delay = 0.002
        got = {}
        t = threading.Thread(target=lambda: got.update(self.chat(talk(n=2))[1]))
        t.start()
        self.soon(lambda: any(a["phase"] == "streaming" and a["chars"] for a in list(self.app.active.values())))
        self.assertEqual(self.app.fix_now(), {"cut": 1, "armed": False})
        t.join(20)
        self.assertTrue(got["content"].endswith("Done: import unicodedata"))
        self.assertEqual(self.event()["trigger"], "you asked")

    def test_the_brief_can_replace_the_old_messages_from_then_on(self):
        self.set(**{"strategy.order": "distill", "distill.remember": True})
        m = talk(3)
        r = self.chat(m)[1]
        self.chat(m + [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": "next"}])
        self.assertEqual(self.engine.stages()[4:], ["one-shot"] if len(self.engine.requests[-1]["messages"]) == 2 else ["main"])
        last = self.engine.requests[-1]["messages"]
        self.assertEqual([x["role"] for x in last], ["system", "user", "assistant", "user"])
        self.assertIn(self.engine.brief, last[1]["content"])

    def test_length_limit(self):
        self.set(**{"trigger.context_chars": 2000})
        self.chat(talk(n=4))
        self.assertEqual(self.engine.stages(), ["distill", "one-shot", "verify"])

    def test_long_conversations_are_condensed_in_parts(self):
        self.set(**{"distill.max_input_chars": 4000, "trigger.context_chars": 2000})
        self.chat(talk(n=6))
        self.assertGreater(self.engine.stages().count("distill"), 2)
        self.assertEqual(self.engine.stages()[-2:], ["one-shot", "verify"])


class Settings(Base):
    def test_the_api_is_only_for_this_computer(self):
        ok = {"X-Loopguard": "1"}
        self.assertEqual(self.request("GET", "/loopguard/api/config")[0], 200)
        self.assertEqual(self.request("GET", "/loopguard/api/config", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.request("PUT", "/loopguard/api/config", {"detect.min_repeats": 5})[0], 403)
        self.assertEqual(self.request("PUT", "/loopguard/api/config", {"detect.min_repeats": 5}, {**ok, "Host": "evil.example"})[0], 403)
        self.set(**{"server.control_key": "s3cret"})
        self.assertEqual(self.request("GET", "/loopguard/api/config", headers={"Host": "lan.example", "X-Loopguard-Key": "s3cret"})[0], 200)
        self.assertNotIn(b"s3cret", self.request("GET", "/loopguard/api/config")[1])

    def test_changes_are_checked_saved_and_used(self):
        ok = {"X-Loopguard": "1"}
        status, data = self.request("PUT", "/loopguard/api/config", {"detect.min_repeats": 1, "verify.enabled": False}, ok)
        self.assertEqual((status, list(json.loads(data)["errors"])), (400, ["detect.min_repeats"]))
        self.assertTrue(self.config.snapshot()["verify.enabled"], "all or nothing")
        for bad in ({"strategy.order": "distill, magic"}, {"distill.extra_body": "x"}, {"server.upstream": "ftp://x"}, {"nope": 1}, {"trigger.live": "yes"}):
            self.assertEqual(self.request("PUT", "/loopguard/api/config", bad, ok)[0], 400, bad)
        self.set(**{"server.upstream_api_key": "k"})
        self.assertEqual(self.request("PUT", "/loopguard/api/config", {"server.upstream_api_key": MASK, "verify.enabled": False}, ok)[0], 200)
        saved = json.loads(self.config.path.read_text())
        self.assertEqual((saved["server"]["upstream_api_key"], saved["verify"]["enabled"]), ("k", False))

    def test_edits_to_the_file_are_picked_up_and_a_broken_file_changes_nothing(self):
        data = json.loads(self.config.path.read_text())
        data["detect"]["min_repeats"] = 9
        data["detect"]["typo"] = 1
        time.sleep(0.02)
        self.config.path.write_text(json.dumps(data))
        self.assertEqual(self.config.snapshot()["detect.min_repeats"], 9)
        self.assertEqual(self.config.problems, ["unknown setting detect.typo"])
        time.sleep(0.02)
        self.config.path.write_text("{")
        self.assertEqual(self.config.snapshot()["detect.min_repeats"], 9)
        self.assertIn("not valid JSON", self.config.problems[0])


class Detection(Base):
    def test_shapes(self):
        o = section(self.config.snapshot(), "detect")

        def seen(where, text):
            d = StreamDetector(o)
            return next((h for i in range(0, len(text), 16) if (h := d.feed(where, text[i:i + 16]))), None)
        for where, text in (("reasoning", "!" * 400), ("reasoning", "..." * 200), ("reasoning", LOOP * 10), ("content", (FILLER * 5) * 5),
                            ("reasoning", "58747693387" * 60), ("tool_args", "x = x + 1\n" * 400), ("reasoning", "我需要再检查一下这个文件，然后再决定。" * 40),
                            ("reasoning", " ".join(f"Wait. Let's do it. OK, step {i}. Let me call the tool now. Hmm, wait." for i in range(30)))):
            self.assertIsNotNone(seen(where, text), text[:40])
        numbers = ", ".join(str(i * 37 % 1009) for i in range(900))
        for where, text in (("content", "| a | b |\n|" + "-" * 300 + "|\n"), ("tool_args", "    0,\n" * 60), ("content", numbers), ("reasoning", numbers)):
            self.assertIsNone(seen(where, text), text[:40])


if __name__ == "__main__":
    unittest.main()
