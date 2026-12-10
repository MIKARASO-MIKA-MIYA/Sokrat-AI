from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from training.prepare import ROOT
from training.settings import hash_file
from training.stage08_data import PLAN
from training.stage08_eval import load_holdout, verify_independence


SERVICE = """
/entrypoint.sh >"/evidence/$1.service.log" 2>&1 &
service=$!
python3 -B /inputs/stage08_eval.py --variant "$1" --model "$2" --holdout /inputs/holdout.json --sha256 "$3" --output "/evidence/$1"
status=$?
kill "$service" 2>/dev/null || true
exit "$status"
"""


def mount(source, target, *, readonly=True):
    return ["--mount", f"type=bind,source={source.resolve()},target={target}" + (",readonly" if readonly else "")]


def evaluate(docker, image, output, release, candidates):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    holdout = ROOT / "docs/reports/stage-08/holdout.json"
    verify_independence(load_holdout(holdout, plan["holdout_sha256"]))
    if hash_file(release) != plan["control_gguf_sha256"]:
        raise ValueError("v1 GGUF does not match the control digest")
    output.mkdir(parents=True, exist_ok=False)
    specifications = [("base", None, False), ("v1", release, False), ("v1-stage08-guards", release, True), *candidates]
    for label, weight, experiment in specifications:
        weights = "/weights/model.gguf" if weight else "/opt/models/base.gguf"
        code = (mount(ROOT / "app", "/srv/tutor/app") if experiment
                else mount(ROOT / "app/quantities.py", "/srv/tutor/app/quantities.py"))
        command = [docker, "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp:size=512m",
                   "--cpuset-cpus", "0-3", "--cpus", "4", "--memory", "8g", "--memory-swap", "8g",
                   "--env", "PYTHONPATH=/srv/tutor", "--env", "PYTHONDONTWRITEBYTECODE=1",
                   "--env", f"MODEL_PATH={weights}", "--env", f"TUTOR_STAGE08_GUARDS={int(experiment)}",
                   *mount(ROOT / "training/stage08_eval.py", "/inputs/stage08_eval.py"),
                   *mount(holdout, "/inputs/holdout.json"), *mount(output, "/evidence", readonly=False),
                   *code, *(mount(weight, weights) if weight else []), "--entrypoint", "/bin/bash",
                   image, "-c", SERVICE, "stage08", label, weights, plan["holdout_sha256"]]
        with (output / "commands.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"variant": label, "command": command}) + "\n")
        with (output / f"{label}.log").open("wb") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        print(label, "exit", completed.returncode, flush=True)
        completed.check_returncode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docker", default=shutil.which("docker") or "docker")
    parser.add_argument("--image", required=True)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", action="append", metavar="NAME=GGUF", default=[])
    args = parser.parse_args()
    candidates = []
    for option in args.candidate:
        name, separator, location = option.partition("=")
        reserved = {"base", "v1", "v1-stage08-guards", *(entry[0] for entry in candidates)}
        if not separator or re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) is None or name in reserved:
            parser.error(f"Invalid or duplicate candidate name: {name}")
        candidates.append((name, Path(location), True))
    evaluate(args.docker, args.image, args.output, args.v1, candidates)


if __name__ == "__main__":
    main()
