"""OpenAI chat gateway backed by one llama-server with per-request loop counts."""
import argparse
import http.client
import json
import signal
import sys
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dory.policy import decide_k, load_policy
from dory.server import Server, free_port, server_args

PREFILL_RATES = Path(__file__).resolve().parents[1] / "results/pi/prefill_rates.json"


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def last_user_text(messages: list[dict]) -> str:
    """Read the last user turn, ignoring tool replies and non-text parts."""
    for message in reversed(messages):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(part["text"] for part in content
                               if isinstance(part, dict) and part.get("type") == "text"
                               and isinstance(part.get("text"), str))
            return ""
    return ""


class _Stats:
    """Observe JSON/SSE for logging without changing the forwarded bytes."""
    def __init__(self):
        self.usage = {}
        self.timings = {}
        self.pending = b""

    def observe(self, body):
        try:
            value = json.loads(body)
            if isinstance(value, dict):
                if isinstance(value.get("usage"), dict):
                    self.usage.update(value["usage"])
                if isinstance(value.get("timings"), dict):
                    self.timings.update(value["timings"])
        except (ValueError, UnicodeError):
            pass

    def stream(self, chunk):
        self.pending += chunk
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            if line.startswith(b"data:"):
                self.observe(line[5:].strip())

    def finish_stream(self):
        if self.pending.startswith(b"data:"):
            self.observe(self.pending[5:].strip())
        self.pending = b""

    def tokens(self):
        def count(usage_key, timing_key):
            value = self.usage.get(usage_key)
            if value is None:
                value = self.timings.get(timing_key)
            return value if type(value) is int and value >= 0 else None
        prompt = count("prompt_tokens", "prompt_n")
        if self.usage.get("prompt_tokens") is None and prompt is not None:
            # llama.cpp prompt_n counts evaluated tokens, excluding cache hits.
            cached = self.timings.get("cache_n", 0)
            if type(cached) is not int or cached < 0:
                prompt = None
            else:
                prompt += cached
        return prompt, count("completion_tokens", "predicted_n")


class Gateway(ThreadingHTTPServer):
    def __init__(self, port=8083, policy_path=Path("results/policy_text.joblib"),
                 gguf=Path("models/dory-q5.gguf"), ctx=131072,
                 log_path=Path("results/logs/gateway.log"), kv_type="q8_0",
                 lock_threshold=None):
        self.lock_threshold = positive_int(lock_threshold if lock_threshold is not None else
                                           json.loads(PREFILL_RATES.read_text())["lock_threshold"])
        self.active_k = None
        self.ctx_tokens = 0
        self.k_locked = False
        policy = load_policy(policy_path)
        if policy["feature_set"] != "text":
            raise ValueError("gateway requires a text policy")
        self.log_path = Path(log_path)
        self.log_lock = threading.Lock()
        self.decision_lock = threading.Lock()
        self.upstream_exit_logged = False

        # Cache only by text. The policy is fixed for this gateway's lifetime.
        @lru_cache(maxsize=256)
        def decision(text):
            return decide_k(policy, text)

        self.decision = decision
        self.upstream = None
        super().__init__(("127.0.0.1", port), _Handler)
        try:
            upstream_port = free_port()
            args = server_args(gguf, 4, upstream_port, slots=1, ctx_per_slot=ctx,
                               kv_type=kv_type, runtime_loops=True, spec_draft_loops=1)
            self.upstream = Server(args, upstream_port)
        except BaseException:
            self.server_close()
            raise

    def update_context(self, stats):
        prompt, completion = stats.tokens()
        if prompt is None or completion is None:
            return
        self.ctx_tokens = prompt + completion
        was_locked = self.k_locked
        if self.k_locked and prompt < self.lock_threshold:
            self.k_locked = False
        elif self.ctx_tokens >= self.lock_threshold and self.active_k is not None:
            self.k_locked = True
        if self.k_locked != was_locked:
            with self.log_lock:
                sys.stderr.write(f"k-lock {'engaged' if self.k_locked else 'released'} "
                                 f"k={self.active_k} ctx_tokens={self.ctx_tokens} "
                                 f"threshold={self.lock_threshold}\n")
                sys.stderr.flush()

    def server_close(self):
        try:
            super().server_close()
        finally:
            if self.upstream is not None:
                self.upstream.stop()
                self.upstream = None

    def log_request(self, k, stats):
        # Logging must never fail a request, even with incomplete upstream metrics.
        try:
            usage, timings = stats.usage, stats.timings

            def metric(values, key, fallback="-"):
                value = values.get(key)
                return fallback if value is None else value

            draft, accepted = timings.get("draft_n"), timings.get("draft_n_accepted")
            acceptance = (accepted / draft if isinstance(draft, (int, float)) and draft > 0
                          and isinstance(accepted, (int, float)) else "-")
            line = (f"time={datetime.now(timezone.utc).isoformat()} k={k} "
                    f"prompt_tokens={metric(usage, 'prompt_tokens', metric(timings, 'prompt_n'))} "
                    f"generated_tokens={metric(usage, 'completion_tokens', metric(timings, 'predicted_n'))} "
                    f"tok/s={metric(timings, 'predicted_per_second')} "
                    f"draft_acceptance={acceptance}\n")
            with self.log_lock:
                try:
                    sys.stderr.write(line)
                    sys.stderr.flush()
                except OSError:
                    pass
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.log_path.open("a") as log:
                        log.write(line)
                except OSError:
                    pass
        except Exception:
            pass

    def log_upstream_exit(self):
        with self.log_lock:
            process = self.upstream._p
            if process.poll() is not None and not self.upstream_exit_logged:
                self.upstream_exit_logged = True
                sys.stderr.write(f"llama-server exited with {process.returncode}; stderr tail:\n"
                                 f"{self.upstream._tail()}\n")
                sys.stderr.flush()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # one metrics line instead of the standard access log

    def do_GET(self):
        if self.path == "/v1/models":
            self._json(200, {"data": [{"id": "dory", "object": "model"}]})
        else:
            self._json(404, {"error": "not found"})

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        # Serialize selection through response accounting: the one slot and its
        # conversation state must see the same request order. Also protects MPS.
        with self.server.decision_lock:
            self._post()

    def _post(self):
        if self.path != "/v1/chat/completions":
            self._json(404, {"error": "not found"})
            return
        stats, k = _Stats(), "-"
        try:
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                messages = body.get("messages", [])
                if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
                    raise ValueError("messages must be a list of objects")
                kwargs = body.setdefault("chat_template_kwargs", {})
                if not isinstance(kwargs, dict):
                    raise ValueError("chat_template_kwargs must be an object")
                kwargs.setdefault("enable_thinking", False)
                text = last_user_text(messages)
            except (ValueError, AttributeError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
                return
            try:
                k = (self.server.active_k if self.server.k_locked
                     else int(self.server.decision(text)))
            except Exception as exc:
                self._json(500, {"error": {"message": f"loop selection failed: {exc}"}})
                return
            body["n_loops"] = k  # always override, including a client-supplied null
            req = urllib.request.Request(self.server.upstream.url + self.path,
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            self.server.active_k = k
            try:
                upstream = urllib.request.urlopen(req, timeout=900)
            except urllib.error.HTTPError as exc:
                upstream = exc  # forward upstream validation errors verbatim too
            except (urllib.error.URLError, http.client.HTTPException, OSError):
                self.server.log_upstream_exit()
                self._json(502, {"error": "upstream unavailable"})
                return
            with upstream:
                self.send_response(upstream.status)
                self.send_header("Content-Type", upstream.headers.get("Content-Type", "application/json"))
                self.end_headers()
                if body.get("stream"):
                    while chunk := upstream.read1(65536):
                        stats.stream(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    stats.finish_stream()
                else:
                    data = upstream.read()
                    stats.observe(data)
                    self.wfile.write(data)
                    self.wfile.flush()
                if upstream.status == 200:
                    self.server.update_context(stats)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # leaving the upstream context closes the generation request
        except (http.client.HTTPException, OSError) as exc:
            self.close_connection = True
            sys.stderr.write(f"upstream response interrupted: {exc}\n")
            sys.stderr.flush()
        finally:
            self.server.log_request(k, stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--policy", type=Path, default=Path("results/policy_text.joblib"))
    parser.add_argument("--gguf", type=Path, default=Path("models/dory-q5.gguf"))
    parser.add_argument("--ctx", type=positive_int, default=131072)
    parser.add_argument("--kv-type", choices=["q8_0", "f16"], default="q8_0")
    parser.add_argument("--lock-threshold", type=positive_int,
                        help="token threshold overriding results/pi/prefill_rates.json")
    args = parser.parse_args(argv)

    def stop(signum, frame):
        raise KeyboardInterrupt

    old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    gateway = None
    try:
        gateway = Gateway(port=args.port, policy_path=args.policy, gguf=args.gguf, ctx=args.ctx,
                          kv_type=args.kv_type, lock_threshold=args.lock_threshold)
        gateway.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if gateway is not None:
            gateway.server_close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
