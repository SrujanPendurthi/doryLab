"""Measure Pi q8 KV memory/prefill or run the deterministic long-context needle.

Run from the repository root with DORY_LLAMA_BIN pointing at the loops build:
  .venv/bin/python scripts/pi_context_check.py measure
  .venv/bin/python scripts/pi_context_check.py needle --ctx 131072
Only one owned server runs at a time; no existing server is stopped.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dory.server import Server, free_port, server_args

RESULTS = ROOT / "results/pi"


def request(server, path, body):
    req = urllib.request.Request(server.url + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=14400) as response:
        return json.load(response)


def save(name, value):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=2) + "\n")


@contextmanager
def measured_server(ctx):
    if subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).returncode == 0:
        raise RuntimeError("another llama-server is running; refusing to start")
    if subprocess.run(["lsof", "-nP", "-iTCP:8083", "-sTCP:LISTEN"], capture_output=True).returncode == 0:
        raise RuntimeError("port 8083 is occupied; refusing to start")
    port = free_port()
    args = server_args(ROOT / "models/dory-q5.gguf", 4, port, slots=1,
                       ctx_per_slot=ctx, kv_type="q8_0", runtime_loops=True,
                       spec_draft_loops=1, extra=["--verbosity", "4"])
    server = Server.__new__(Server)
    done = threading.Event()
    measurement = {"ctx": ctx, "peak_rss_kib": 0, "samples": 0, "args": args}

    def poll():
        while not done.is_set():
            process = getattr(server, "_p", None)
            if process is not None:
                result = subprocess.run(["ps", "-o", "rss=", "-p", str(process.pid)],
                                        capture_output=True, text=True)
                if result.stdout.strip():
                    measurement["peak_rss_kib"] = max(measurement["peak_rss_kib"], int(result.stdout))
                    measurement["samples"] += 1
            done.wait(0.1)

    thread = threading.Thread(target=poll)
    thread.start()
    try:
        Server.__init__(server, args, port)
        yield server, measurement
    finally:
        done.set()
        thread.join()
        if hasattr(server, "_p") and not server._err.closed:
            server._err.seek(0)
            log = server._err.read().decode(errors="replace")
            measurement["buffer_log"] = [line for line in log.splitlines()
                                         if "KV buffer size" in line or "K (" in line
                                         or "compute buffer size" in line]
            server.stop()
        measurement["peak_rss_gb"] = measurement["peak_rss_kib"] * 1024 / 1e9


def chat(server, prompt, k, max_tokens=32):
    start = time.monotonic()
    response = request(server, "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}], "n_loops": k,
        "max_tokens": max_tokens, "temperature": 0, "seed": 0,
        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    return {"wall_seconds": time.monotonic() - start, "usage": response.get("usage"),
            "timings": response.get("timings"),
            "output": response["choices"][0]["message"].get("content") or ""}


def prose(lines):
    return "".join(f"Archive entry {i}: The gardener watered the trees beside the quiet river. "
                   "The weather was mild and the path was clear.\n" for i in range(lines))


def measure():
    memory = {"measured_utc": datetime.now(timezone.utc).isoformat(), "kv_type": "q8_0",
              "draft_kv_type": "q8_0", "spec_draft_loops": 1,
              "rss_sampling_seconds": 0.1, "measurements": []}
    for ctx in (65536, 98304, 131072):
        print(f"memory ctx={ctx}: starting", flush=True)
        with measured_server(ctx) as (server, row):
            row["warmups"] = {str(k): chat(server, "Say hello in one short sentence.", k, 16)
                              for k in (1, 2, 4)}
        memory["measurements"].append(row)
        save("context_memory.json", memory)
        print(f"memory ctx={ctx}: peak={row['peak_rss_gb']:.3f} GB", flush=True)
    accepted = [r["ctx"] for r in memory["measurements"] if r["peak_rss_gb"] <= 15]
    if not accepted:
        raise RuntimeError("no measured context fits 15 GB")
    chosen = max(accepted)
    memory["chosen_ctx"] = chosen
    save("context_memory.json", memory)
    rates = {"measured_utc": datetime.now(timezone.utc).isoformat(), "ctx": chosen,
             "kv_type": "q8_0", "draft_kv_type": "q8_0", "spec_draft_loops": 1,
             "lock_seconds": 10, "measurements": {}}
    with measured_server(chosen) as (server, _):
        tokens = request(server, "/tokenize", {"content": prose(160)})["tokens"][:4096]
        for k in (1, 2, 4):
            start = time.monotonic()
            response = request(server, "/completion", {"prompt": tokens, "n_predict": 8,
                                "n_loops": k, "cache_prompt": False, "temperature": 0, "seed": 0})
            rates["measurements"][str(k)] = {"timings": response["timings"],
                                                    "wall_seconds": time.monotonic() - start}
            print(f"prefill k={k}: {response['timings']}", flush=True)
    rates["prompt_per_second"] = {k: row["timings"]["prompt_per_second"]
                                  for k, row in rates["measurements"].items()}
    rates["lock_threshold"] = int(10 * min(rates["prompt_per_second"].values())) // 256 * 256
    save("prefill_rates.json", rates)


def needle(ctx):
    fact = "The secret passphrase for the Cedar Observatory is violet otter seven."
    question = "What is the secret passphrase for the Cedar Observatory? Reply with only the passphrase."
    result = {"measured_utc": datetime.now(timezone.utc).isoformat(), "ctx": ctx,
              "kv_type": "q8_0", "spec_draft_loops": 1, "fact": fact,
              "expected": "violet otter seven", "target_tokens": 100000,
              "timeout_seconds": 14400, "runs": {}}
    with measured_server(ctx) as (server, memory):
        # Size once from the tokenizer, then freeze identical text for both k.
        unit = len(request(server, "/tokenize", {"content": prose(100)})["tokens"])
        lines = int(100000 / unit * 100)
        prompt = ("Read this archive and answer the final question.\n" + fact + "\n" +
                  prose(lines) + "\n" + question)
        result["user_text_tokens"] = len(request(server, "/tokenize", {"content": prompt})["tokens"])
        result["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
        result["filler_lines"] = lines
        save("needle.json", result)
        for k in (1, 4):
            print(f"needle k={k}: {result['user_text_tokens']} user tokens, starting", flush=True)
            row = chat(server, prompt, k, 64)
            row["passed"] = result["expected"] in row["output"].lower()
            result["runs"][str(k)] = row
            save("needle.json", result)
            print(f"needle k={k}: {row}", flush=True)
    result["memory"] = memory
    save("needle.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["measure", "needle"])
    parser.add_argument("--ctx", type=int, default=131072)
    args = parser.parse_args()
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    if args.mode == "measure":
        measure()
    else:
        needle(args.ctx)


if __name__ == "__main__":
    main()
