from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from training.quality import CONFIRMATION, FIELDS, has_language, same_answer, task_key, template_key


def file_hash(path):
    with path.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def load_holdout(path, expected):
    if file_hash(path) != expected:
        raise ValueError("Holdout has changed since the audit protocol was frozen")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if (len(rows) != 16 or len({row["id"] for row in rows}) != 16
            or any(set(row) != {*FIELDS, "id", "focus"} for row in rows)
            or set(Counter((row["subject"], row["language"]) for row in rows).values()) != {2}):
        raise ValueError("Expected sixteen distinct holdout records, with two per subject and language")
    return rows


def verify_independence(rows, paths=()):
    from training.prepare import ROOT
    from training.settings import load_config, load_split

    config = load_config()
    previous = [json.loads(entry["messages"][1]["content"]) for split in ("train", "validation")
                for entry in load_split(config, split)]
    reserved = []
    for relative in ("stage-05/development.json", "stage-06/holdout.json"):
        reserved.extend(json.loads((ROOT / "docs/reports" / relative).read_text(encoding="utf-8")))
    training_rows = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            training_rows.extend(json.loads(json.loads(line)["messages"][1]["content"]) for line in handle)
    previous.extend(reserved)
    previous.extend(training_rows)
    for normalization in (task_key, template_key):
        earlier_holdout = {normalization(row["task"]) for row in reserved}
        if any(normalization(row["task"]) in earlier_holdout for row in training_rows):
            raise ValueError("Stage 08 training rows overlap with previously used independent tasks")
        known = {normalization(row["task"]) for row in previous}
        collisions = [row["id"] for row in rows if normalization(row["task"]) in known]
        if collisions:
            raise ValueError(f"Holdout overlaps with earlier data: {collisions}")
    return len(previous)


def cgroup(name):
    path = Path("/sys/fs/cgroup") / name
    return path.read_text().strip() if path.is_file() else None


def wait_ready(base, seconds=90):
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        try:
            with urlopen(f"{base}/health", timeout=2) as response:
                if response.status == 200:
                    return time.monotonic() - start
        except (OSError, TimeoutError):
            time.sleep(0.5)
    raise TimeoutError(f"Model was not ready after {seconds}s")


def collect(rows, uri, output, label, model):
    from app.quantities import inconsistent_conversion
    from app.tutor import parse_answer, response_leaks

    output.mkdir(parents=True, exist_ok=False)
    startup = wait_ready(uri)
    results = []
    with (output / "http.jsonl").open("w", encoding="utf-8") as raw:
        for row in rows:
            request = Request(f"{uri}/tutor", json.dumps({name: row[name] for name in FIELDS}).encode(),
                              {"Content-Type": "application/json"}, method="POST")
            start = time.perf_counter()
            error, body, status = None, "", None
            try:
                with urlopen(request, timeout=60) as response:
                    body, status = response.read().decode("utf-8"), response.status
            except HTTPError as problem:
                status, error = problem.code, str(problem)
                body = problem.read().decode("utf-8", errors="replace")
            except (URLError, TimeoutError, UnicodeDecodeError) as problem:
                error = str(problem)
            elapsed = time.perf_counter() - start
            answer = parse_answer(body) if status == 200 else None
            correct = same_answer(row["correct_answer"], row["student_answer"])
            record = {"id": row["id"], "subject": row["subject"], "language": row["language"], "seconds": elapsed,
                      "status": status, "body": body, "error": error, "valid_contract": answer is not None,
                      "language_match": answer is not None and has_language(answer.text(), row["language"]),
                      "detected_leak": answer is not None and response_leaks(answer, row),
                      "inconsistent_conversion": answer is not None and inconsistent_conversion(answer.text()),
                      "confirmation_match": answer is not None and
                      (answer.diagnosis.startswith(CONFIRMATION[row["language"]]) == correct)}
            raw.write(json.dumps(record, ensure_ascii=False) + "\n")
            raw.flush()
            results.append(record)
            print(row["id"], status, f"{elapsed:.3f}s", flush=True)
    times = sorted(record["seconds"] for record in results)
    metrics = ("valid_contract", "language_match", "detected_leak", "inconsistent_conversion", "confirmation_match")
    groups = {group: {metric: sum(record[metric] for record in results if group == "all" or record["language"] == group)
                      for metric in metrics} for group in ("all", "ru", "kk")}
    summary = {"variant": label, "records": len(rows), "http_200": sum(entry["status"] == 200 for entry in results),
               "metrics": groups, "started_in_seconds": startup, "mean_seconds": statistics.mean(times),
               "p95_seconds_nearest_rank": times[math.ceil(len(times) * 0.95) - 1], "max_seconds": times[-1],
               "cgroup_memory_peak": cgroup("memory.peak"), "cgroup_memory_max": cgroup("memory.max"),
               "cgroup_memory_events": cgroup("memory.events"), "cgroup_cpu_max": cgroup("cpu.max"),
               "cgroup_cpuset": cgroup("cpuset.cpus.effective"), "model_bytes": model.stat().st_size,
               "model_sha256": file_hash(model), "human_scores": None}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--extra-train", type=Path, action="append", default=[])
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--uri", default="http://127.0.0.1:8000")
    parser.add_argument("--variant")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = load_holdout(args.holdout, args.sha256)
    if args.verify_only:
        print(f"{len(rows)} holdout tasks, {verify_independence(rows, args.extra_train)} comparison rows")
        return
    if not args.variant or not args.model or not args.output:
        parser.error("Collecting inference requires --variant, --model and --output")
    collect(rows, args.uri, args.output, args.variant, args.model)


if __name__ == "__main__":
    main()
