"""Convert the merged checkpoint and load-test each quant with the exact llama.cpp build."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from training.merge import check_saved_model
from training.prepare import CONFIG
from training.settings import ARCHITECTURE, hash_file, load_config, write_json


LLAMA_REPOSITORY = "https://github.com/ggml-org/llama.cpp"
GGUF_TYPES = {"Q8_0": 7, "Q4_K_M": 15, "Q5_K_M": 17}


def source_commit(source: Path, expected: str) -> str:
    # The released source is checked out detached. This also works in the organizer image without Git.
    head = (source / ".git" / "HEAD").read_text(encoding="ascii").strip()
    if head != expected:
        raise ValueError(f"llama.cpp source must be checked out detached at {expected}")
    return head


def provision(config: dict, folder: Path) -> tuple[Path, Path]:
    spec = config["export"]
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "source"
    if not source.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", spec["llama_tag"],
                        f"{LLAMA_REPOSITORY}.git", str(source)], check=True)
    source_commit(source, spec["llama_commit"])

    name = f"llama-{spec['llama_tag']}-bin-ubuntu-x64.tar.gz"
    archive = folder / name
    if not archive.is_file():
        url = f"{LLAMA_REPOSITORY}/releases/download/{spec['llama_tag']}/{name}"
        partial = archive.with_suffix(".part")
        with urlopen(Request(url, headers={"User-Agent": "qwen-sft-export"}), timeout=60) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        if hash_file(partial) != spec["ubuntu_cpu_archive_sha256"]:
            raise ValueError("CPU binary archive SHA-256 mismatch")
        partial.replace(archive)
    if hash_file(archive) != spec["ubuntu_cpu_archive_sha256"]:
        raise ValueError("CPU binary archive SHA-256 mismatch")
    binaries = folder / "release"
    if not binaries.exists():
        binaries.mkdir()
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(binaries)], check=True)
    servers = list(binaries.rglob("llama-server"))
    if len(servers) != 1 or not (servers[0].parent / "llama-quantize").is_file():
        raise RuntimeError("The pinned Ubuntu release must contain llama-server and llama-quantize")
    return source, servers[0].parent


def binary_environment(directory: Path) -> dict:
    key = "LD_LIBRARY_PATH"
    existing = os.environ.get(key)
    return {**os.environ, key: str(directory) + (os.pathsep + existing if existing else "")}


def verify_binaries(config: dict, directory: Path) -> str:
    env = binary_environment(directory)
    server = subprocess.run([str(directory / "llama-server"), "--version"], env=env, check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    version = server.stdout.strip()
    tag = config["export"]["llama_tag"].removeprefix("b")
    commit = config["export"]["llama_commit"][:9]
    if not re.search(rf"\b{re.escape(tag)}\b", version) or commit not in version:
        raise ValueError(f"Unexpected llama-server version: {version}")
    help_result = subprocess.run([str(directory / "llama-quantize"), "--help"], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if any(kind not in help_result.stdout for kind in config["export"]["quantizations"]):
        raise ValueError("Pinned quantizer does not advertise all requested formats")
    return version


def validate_gguf(path: Path, quant: str) -> dict:
    from gguf import GGUFReader

    with path.open("rb") as handle:
        if handle.read(4) != b"GGUF":
            raise ValueError(f"Invalid GGUF header: {path}")
    reader = GGUFReader(path)
    architecture = reader.get_field("general.architecture").contents()
    typ = int(reader.get_field("general.file_type").contents())
    if architecture != "qwen35" or typ != GGUF_TYPES[quant] or not reader.tensors:
        raise ValueError(f"Unexpected GGUF architecture/type for {path}: {architecture}/{typ}")
    eos = int(reader.get_field("tokenizer.ggml.eos_token_id").contents())
    return {"architecture": architecture, "file_type": typ, "tensors": len(reader.tensors), "eos_token_id": eos}


def test_runtime(config: dict, directory: Path, model: Path, log: Path) -> dict:
    spec = config["export"]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    command = [str(directory / "llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "-ngl", "0", "-t", str(spec["threads"]), "-c", str(config["max_length"]), "-np", "1"]
    with log.open("w", encoding="utf-8") as handle:
        start = time.perf_counter()
        process = subprocess.Popen(command, env=binary_environment(directory), stdout=handle, stderr=subprocess.STDOUT)
        try:
            while time.perf_counter() - start < spec["startup_timeout_s"]:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited before ready, see {log}")
                try:
                    with opener.open(url + "/health", timeout=1) as response:
                        if response.status == 200 and json.load(response).get("status") == "ok":
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError(f"llama-server startup timed out, see {log}")
            ready = time.perf_counter() - start
            payload = {"messages": [{"role": "user", "content": "Продолжи короткую фразу: для проверки решения"}],
                       "temperature": 0, "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}}
            request = Request(url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                              headers={"Content-Type": "application/json"}, method="POST")
            with opener.open(request, timeout=40) as response:
                result = json.load(response)
                if response.status != 200 or not result.get("choices") or result["usage"]["completion_tokens"] < 1:
                    raise RuntimeError(f"llama-server did not complete generation, see {log}")
            return {"ready_seconds": ready, "completion_tokens": result["usage"]["completion_tokens"], "cpu_threads": spec["threads"]}
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def command_log(command: list[str], log: Path, env: dict | None = None) -> None:
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed with code {result.returncode}, see {log}")


def run(config: dict, merged: Path, output: Path, source: Path, binaries: Path, scratch: Path | None) -> None:
    weights = check_saved_model(merged)
    merge_info = json.loads((merged / "merge_report.json").read_text(encoding="utf-8"))
    expected = {row["name"]: row["sha256"] for row in merge_info["weights"]}
    if merge_info["base_revision"] != config["model_revision"] or {file.name: hash_file(file) for file in weights} != expected:
        raise ValueError("Merged weights do not match their validation manifest")
    revision = source_commit(source, config["export"]["llama_commit"])
    binaries = binaries.resolve()
    version = verify_binaries(config, binaries)
    sys.path.insert(0, str(source.resolve() / "gguf-py"))
    output.mkdir(parents=True, exist_ok=False)
    env = binary_environment(binaries)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="qwen-f16-") as temp:
        f16 = Path(temp) / "intermediate-f16.gguf"
        command_log([sys.executable, str(source / "convert_hf_to_gguf.py"), str(merged),
                     "--outfile", str(f16), "--outtype", "f16"], output / "conversion.log")
        variants = []
        for kind in config["export"]["quantizations"]:
            name = kind.lower()
            model = output / f"model-{name}.gguf"
            command_log([str(binaries / "llama-quantize"), str(f16), str(model), kind,
                         str(config["export"]["threads"])], output / f"quantize-{name}.log", env)
            metadata = validate_gguf(model, kind)
            runtime = test_runtime(config, binaries, model, output / f"runtime-{name}.log")
            variants.append({"name": model.name, "quantization": kind, "bytes": model.stat().st_size,
                             "sha256": hash_file(model), **metadata, "runtime": runtime})
            print(f"Verified {model.name} with llama.cpp {config['export']['llama_tag']}", flush=True)
    write_json(output / "export_manifest.json", {"llama_commit": revision, "runtime_version": version,
                                                 "adapter_sha256": merge_info["adapter_sha256"], "variants": variants})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--toolchain", type=Path, help="directory for the pinned source and Ubuntu CPU asset")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--llama-src", type=Path)
    parser.add_argument("--bin-dir", type=Path)
    parser.add_argument("--merged", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scratch", type=Path, help="temporary filesystem for the intermediate full F16 GGUF")
    args = parser.parse_args()
    config = load_config(args.config)
    if not args.prepare_only and (args.merged is None or args.output is None):
        parser.error("--merged and --output are required for conversion")
    if args.toolchain and not (args.llama_src or args.bin_dir):
        source, binaries = provision(config, args.toolchain)
    elif args.llama_src and args.bin_dir and not args.toolchain:
        source, binaries = args.llama_src, args.bin_dir
    else:
        parser.error("Use --toolchain, or both --llama-src and --bin-dir")
    if args.prepare_only:
        converter = subprocess.run([sys.executable, str(source / "convert_hf_to_gguf.py"), "--print-supported-models"],
                                   check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if ARCHITECTURE not in converter.stdout:
            raise RuntimeError(f"Pinned converter does not advertise {ARCHITECTURE}")
        print(verify_binaries(config, binaries.resolve()))
        return
    run(config, args.merged, args.output, source, binaries, args.scratch)


if __name__ == "__main__":
    main()
