#!/usr/bin/env python3
"""loopguard: catches endless loops between a coding agent and a local model server, and repairs them.

  python3 loopguard.py serve              run in this window
  python3 loopguard.py start | stop       run in the background, or end that
  python3 loopguard.py fix                same as the Fix now button
  python3 loopguard.py status             what it is doing
  python3 loopguard.py set KEY VALUE      change a setting, e.g.  set server.upstream http://192.168.1.20:8080/v1
"""
import argparse
import json
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lg.config import DOCKER, FIELDS, Config  # noqa: E402


def call(config, method, path, timeout=5):
    o = config.snapshot()
    host = o["server.host"] if o["server.host"] not in ("0.0.0.0", "::", "") else "127.0.0.1"
    url = f"http://{'[' + host + ']' if ':' in host else host}:{o['server.port']}/loopguard/api/{path}"
    headers = {"X-Loopguard": "1", "X-Loopguard-Key": o["server.control_key"]}
    request = urllib.request.Request(url, b"{}" if method == "POST" else None, headers, method=method)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as r:
        return json.load(r)


def running(config):
    try:
        return call(config, "GET", "status")
    except (OSError, ValueError):
        return None


def start(config, args):
    if running(config):
        return 0
    log = config.path.parent / "loopguard.log"
    detach = {"creationflags": 0x00000008 | 0x00000200 | 0x08000000} if sys.platform == "win32" else {"start_new_session": True}
    with open(log, "ab") as f:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--config", str(config.path), "serve"],
                                   stdin=subprocess.DEVNULL, stdout=f, stderr=f, cwd=str(config.path.parent), **detach)
    for _ in range(100):
        if running(config):
            return 0
        if process.poll() is not None:
            break
        time.sleep(0.1)
    print(f"loopguard did not start; see {log}", file=sys.stderr)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="settings file (default: ~/.qwen/loopguard/config.json)")
    ap.add_argument("command", choices=["serve", "start", "stop", "fix", "status", "set"])
    ap.add_argument("rest", nargs="*")
    args = ap.parse_args()
    config = Config(args.config)
    for p in config.fixed_problems + config.problems:
        print(f"[loopguard] {p}", file=sys.stderr)
    if args.command == "serve":
        from lg.server import make_server
        server = make_server(config)
        host, port = server.server_address[:2]
        o = config.snapshot()
        # docker stop sends SIGTERM, which a container's first process ignores unless it asks for it
        signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        if DOCKER:
            host = "127.0.0.1"                       # as seen from outside the container
        print(f"[loopguard] engine    {o['server.upstream']}\n[loopguard] agents    http://{host}:{port}/v1\n"
              f"[loopguard] settings  http://{host}:{port}/loopguard/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    if args.command == "start":
        return start(config, args)
    if args.command == "set":
        if len(args.rest) != 2 or args.rest[0] not in FIELDS:
            print("usage: set KEY VALUE   keys: " + ", ".join(FIELDS), file=sys.stderr)
            return 2
        key, value = args.rest
        if FIELDS[key]["type"] in ("bool", "int", "float", "json"):
            try:
                value = json.loads(value)
            except ValueError:
                pass                                 # the check below says what is wrong
        errors = config.update({key: value})
        for k, e in errors.items():
            print(f"{k} {e}", file=sys.stderr)
        return 1 if errors else 0
    if not running(config):
        print("loopguard is not running", file=sys.stderr)
        return 1
    if args.command == "status":
        s = running(config)
        print(json.dumps({**s, "events": s["events"][:3]}, indent=2, ensure_ascii=False))
    elif args.command == "stop":
        call(config, "POST", "stop")
    else:
        r = call(config, "POST", "fix")
        print("stopped the reply; fixing it now" if r["cut"] else "the next request will be fixed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
