import csv
import json
import os
import statistics
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from app.leak import leaks_answer
from app.tutor import RuleBackend, parse_answer
from training.quality import has_language, leak_reasons

ROOT = Path("/stage04")
ENGINE = "http://127.0.0.1:8081"
API = "http://127.0.0.1:8000"
IDS = "24 31 56 74 28 34 79 99 59 22 23 77 9 53 94 100".split()
CAPTURE = []

class TraceProxy(BaseHTTPRequestHandler):
    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        try:
            response = requests.request(self.command, ENGINE + self.path, data=body,
                                        headers={"Content-Type": "application/json"}, timeout=35)
            if self.command == "POST":
                CAPTURE.append(response.json())
            self.send_response(response.status_code)
            self.end_headers()
            self.wfile.write(response.content)
        except (requests.RequestException, OSError, ValueError) as error:
            print(json.dumps({"proxy_error": str(error)}), flush=True)

    def log_message(self, *args):
        pass

def read_cgroup(name):
    path = Path("/sys/fs/cgroup") / name
    return path.read_text().strip() if path.exists() else None

def await_api():
    end = time.monotonic() + 55
    while time.monotonic() < end:
        try:
            if requests.get(API + "/health", timeout=1).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.15)
    raise RuntimeError("API not ready in 55 seconds")

def main():
    started = time.monotonic()
    proxy = ThreadingHTTPServer(("127.0.0.1", 8082), TraceProxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    await_api()
    print(json.dumps({"ready_after_exec_s": time.monotonic() - started, "cpu.max": read_cgroup("cpu.max"),
                      "memory.max": read_cgroup("memory.max"), "memory.swap.max": read_cgroup("memory.swap.max"),
                      "interfaces": os.listdir("/sys/class/net")}))
    with (ROOT / "data/check.csv").open(encoding="utf-8", newline="") as stream:
        tasks = {row["id"]: row for row in csv.DictReader(stream)}
    results = []
    for task_id in IDS:
        row = tasks[task_id]
        inputs = {key: row[key] for key in ("id", "language", "subject", "task", "student_answer", "correct_answer")}
        CAPTURE.clear()
        start = time.monotonic()
        try:
            response = requests.post(API + "/tutor", json=inputs, timeout=30)
            status, body = response.status_code, response.text
        except requests.RequestException as error:
            status, body = None, str(error)
        elapsed = time.monotonic() - start
        completion = CAPTURE[-1] if CAPTURE else {}
        choice = (completion.get("choices") or [{}])[0]
        raw = choice.get("message", {}).get("content") or ""
        served = parse_answer(body)
        parsed = parse_answer(raw)
        fallback = RuleBackend().answer(inputs).to_dict()
        output = served.to_dict() if served else None
        text = served.text() if served else ""
        used = "full_fallback" if output == fallback else (
            "unchanged_model" if parsed and parsed.to_dict() == output else "repaired" if output else "invalid")
        info = {"input": inputs, "reference": {k: row[k] for k in ("ref_diagnosis", "ref_hints", "ref_check")},
                "correct": row["is_correct"], "http_status": status, "latency_s": elapsed,
                "raw": raw, "raw_json_contract": parsed is not None, "finish_reason": choice.get("finish_reason"),
                "usage": completion.get("usage"), "timings": completion.get("timings"), "answer": output,
                "kind": used, "error_or_invalid_body": body if served is None else None,
                "language_ok": bool(served and has_language(text, inputs["language"])),
                "leak_guard_flags": leak_reasons(output or {}, row["correct_answer"], row["task"]) if output else [],
                "leak_official": row["is_correct"] != "true" and leaks_answer(text, row["correct_answer"], row["task"]),
                "raw_leak_guard_flags": leak_reasons(parsed.to_dict() if parsed else {"diagnosis": raw, "hint_steps": [], "check_question": ""},
                                                      row["correct_answer"], row["task"]), "memory_current_bytes": read_cgroup("memory.current")}
        print(json.dumps(info, ensure_ascii=False), flush=True)
        results.append(info)
    latencies = sorted(x["latency_s"] for x in results)
    print(json.dumps({"summary": True, "counts": dict(Counter(x["kind"] for x in results)),
                      "finish_reasons": dict(Counter(x["finish_reason"] for x in results)),
                      "raw_json_contract": sum(x["raw_json_contract"] for x in results),
                      "api_json_contract": sum(x["answer"] is not None for x in results),
                      "language_ok": sum(x["language_ok"] for x in results),
                      "raw_guard_flags": sum(bool(x["raw_leak_guard_flags"]) for x in results),
                      "guard_flags": sum(bool(x["leak_guard_flags"]) for x in results),
                      "official_leaks": sum(x["leak_official"] for x in results),
                      "missing_upstream_completion": sum(x["usage"] is None for x in results),
                      "client_timeouts": sum(x["http_status"] is None for x in results),
                      "mean_s": statistics.mean(latencies), "p50_s": statistics.median(latencies),
                      "p95_s": latencies[-1], "max_s": latencies[-1], "memory_peak_bytes": read_cgroup("memory.peak"),
                      "memory_events": read_cgroup("memory.events"), "total_s": time.monotonic() - started}), flush=True)

if __name__ == "__main__":
    main()
