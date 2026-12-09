"""Configuration and dataset provenance shared by training and evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from training.prepare import CONFIG, OUTPUT
from training.validate import read_jsonl


MODEL_ID = "Qwen/Qwen3.5-0.8B"
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"


def load_config(path: Path = CONFIG) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["model_id"] != MODEL_ID:
        raise ValueError(f"This pipeline expects {MODEL_ID}")
    return config


def hash_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_split(config: dict, name: str, directory: Path = OUTPUT) -> list[dict]:
    if name not in ("train", "validation"):
        raise ValueError("Only the prepared train and validation splits may enter this pipeline")
    expected = config["prepared_splits"][name]
    path = directory / f"{name}.jsonl"
    if hash_file(path) != expected["sha256"]:
        raise ValueError(f"SHA-256 differs for {path}")
    examples = read_jsonl(path)
    if len(examples) != expected["records"]:
        raise ValueError(f"Unexpected row count in {path}")
    return examples


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
