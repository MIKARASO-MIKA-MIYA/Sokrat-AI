import json
import math
import os
import statistics
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from app.tutor import RuleBackend, parse_answer, response_leaks
from training.quality import has_language

FOLDER = Path("/audit/docs/reports/stage-06")
ENGINE = "http://127.0.0.1:8081"
API = "http://127.0.0.1:8000"
CAPTURE = []

class TraceProxy(BaseHTTPRequestHandler):
    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        try:
            with requests.Session() as s:
                s.trust_env = False
                response = s.request(self.command, ENGINE + self.path, data=body,
                                     headers={"Content-Type": "application/json"}, timeout=27)
            if self.command == "POST":
                CAPTURE.append((json.loads(body), response.json()))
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

def main():
    started = time.monotonic()
    proxy = ThreadingHTTPServer(("127.0.0.1", 8082), TraceProxy)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    client = requests.Session()
    client.trust_env = False
    for _ in range(275):
        try:
            if client.get(API + "/health", timeout=1).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(0.2)
    else:
        raise RuntimeError("API not ready")
    print(json.dumps({"startup_after_exec_s":time.monotonic()-started,"cpu.max":read_cgroup("cpu.max"),
                      "memory.max":read_cgroup("memory.max"),"interfaces":os.listdir("/sys/class/net")}))
    args = ("id", "subject", "language", "task", "correct_answer", "student_answer")
    rows = json.loads((FOLDER / os.getenv("EVAL_SET","holdout.json")).read_text(encoding="utf-8"))
    records = []
    for row in rows:
        payload = {key:row[key] for key in args}
        CAPTURE.clear()
        start = time.monotonic()
        try:
            response = client.post(API + "/tutor", json=payload, timeout=30)
            status, body = response.status_code, response.text
        except requests.RequestException as error:
            status, body = None, str(error)
        elapsed = time.monotonic() - start
        upstream, completion = CAPTURE[-1] if CAPTURE else ({}, {})
        choice = (completion.get("choices") or [{}])[0]
        raw = (choice.get("message") or {}).get("content") or ""
        served = parse_answer(body) if status == 200 else None
        parsed = parse_answer(raw)
        answer = served.to_dict() if served else None
        rule = RuleBackend().answer(payload).to_dict()
        state = ("fallback" if answer == rule else "invalid" if answer is None else
                 "model" if parsed and parsed.to_dict() == answer else "repaired")
        messages = upstream.get("messages", [])
        record = {"input":row,"latency_s":elapsed,"http_status":status,"state":state,
                  "answer":answer,"raw":raw,"invalid_body":body if not served else None,
                  "examples":messages[1:-1],"usage":completion.get("usage"),"stop":choice.get("finish_reason"),
                  "leak":bool(served and response_leaks(served,payload)),
                  "language":bool(served and has_language(served.text(),row["language"])),
                  "raw_leak":bool(parsed and response_leaks(parsed,payload)),
                  "raw_json":parsed is not None}
        print(json.dumps(record, ensure_ascii=False), flush=True)
        records.append(record)
    latencies = sorted(r["latency_s"] for r in records)
    print(json.dumps({"summary":True,"records":len(rows),"states":dict(Counter(r["state"] for r in records)),
                      "examples":sum(bool(r["examples"]) for r in records),
                      "leaks":sum(r["leak"] for r in records),"raw_leaks":sum(r["raw_leak"] for r in records),
                      "raw_json":sum(r["raw_json"] for r in records),"language":sum(r["language"] for r in records),
                      "timeout":sum(r["http_status"] is None for r in records),"longer_30":sum(x>30 for x in latencies),
                      "mean_s":statistics.mean(latencies),"p50_s":statistics.median(latencies),
                      "p95_s":latencies[math.ceil(.95*len(latencies))-1],"max_s":latencies[-1],
                      "peak_bytes":read_cgroup("memory.peak"),"events":read_cgroup("memory.events")}), flush=True)

if __name__ == "__main__":
    main()
