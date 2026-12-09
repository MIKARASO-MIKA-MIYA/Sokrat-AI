"""Check JSONL, provenance, grouping and optionally the pinned Qwen token labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from training.prepare import OUTPUT, build
from training.quality import (CONFIRMATION, FIELDS, HYPOTHESIS, LANGUAGES, SUBJECTS, has_bad_unicode,
                              has_language, leak_reasons, same_answer, target_errors, task_key, template_key)


def unique_object(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def safe_json(line: str):
    return json.loads(line, object_pairs_hook=unique_object)


def read_jsonl(path: Path) -> list[dict]:
    entries = []
    with path.open(encoding="utf-8", newline="") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                if not line.endswith("\n") or line.endswith("\r\n") or not line.strip():
                    raise ValueError("expected one nonempty LF-terminated JSON record")
                entries.append(safe_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return entries


def validate_example(example: dict, config: dict) -> dict:
    if not isinstance(example, dict) or set(example) != {"messages"}:
        raise ValueError("Expected messages only")
    messages = example["messages"]
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError("Expected exactly three messages")
    for message, role in zip(messages, ("system", "user", "assistant"), strict=True):
        if (not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != role
                or not isinstance(message["content"], str) or not message["content"].strip()
                or has_bad_unicode(message["content"])):
            raise ValueError(f"Invalid {role} message")
    if messages[0]["content"] != config["system_prompt"]:
        raise ValueError("Unexpected system prompt")
    source, target = (safe_json(message["content"]) for message in messages[1:])
    if (not isinstance(source, dict) or set(source) != set(FIELDS)
            or any(not isinstance(field, str) or not field.strip() or has_bad_unicode(field) for field in source.values())):
        raise ValueError("Unexpected input fields")
    lang = source["language"]
    if (source["subject"] not in SUBJECTS or lang not in LANGUAGES or not has_language(source["task"], lang)
            or not isinstance(target, dict)):
        raise ValueError("Invalid subject, language, or target JSON object")
    reasons = target_errors(target, lang)
    if not reasons:
        reasons = leak_reasons(target, source["correct_answer"], source["task"])
    if reasons:
        raise ValueError(", ".join(reasons))
    student_right = same_answer(source["correct_answer"], source["student_answer"])
    prefix = CONFIRMATION[lang] if student_right else HYPOTHESIS[lang]
    if not target["diagnosis"].startswith(prefix):
        raise ValueError("Diagnosis lacks a confirmation or an explicitly tentative explanation")
    return source


def verify_no_overlap(train: list[dict], validation: list[dict]) -> None:
    for key in (task_key, template_key):
        left = {key(source["task"]) for source in train}
        right = {key(source["task"]) for source in validation}
        if left & right:
            raise ValueError("An exact or numeric task template crosses the splits")


def verify_artifacts(output: Path) -> tuple[dict, list[dict], list[dict], dict]:
    config, train, validation, review, summary = build()
    inputs, entries = {}, {}
    for name, expected in (("train", train), ("validation", validation)):
        path = output / f"{name}.jsonl"
        entries[name] = read_jsonl(path)
        inputs[name] = []
        for line_no, example in enumerate(entries[name], 1):
            try:
                inputs[name].append(validate_example(example, config))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
        if entries[name] != [example for _, example in expected]:
            raise ValueError(f"{name} is different from a fresh preparation of train.csv")
    verify_no_overlap(inputs["train"], inputs["validation"])
    if {row["topic"] for row, _ in train} & {row["topic"] for row, _ in validation}:
        raise ValueError("A topic crosses the splits")
    if read_jsonl(output / "review.jsonl") != review or safe_json((output / "summary.json").read_text(encoding="utf-8")) != summary:
        raise ValueError("Preparation report differs from a fresh preparation")
    return config, entries["train"], entries["validation"], summary


def verify_tokenization(entries: list[dict], tokenizer, config: dict) -> dict:
    from training.sft import IGNORE_INDEX, encode_for_sft

    lengths, supervised_lengths = [], []
    for line, example in enumerate(entries, 1):
        try:
            features = encode_for_sft(example, tokenizer, config)
        except ValueError as exc:
            raise ValueError(f"Tokenization example {line}: {exc}") from exc
        ids, labels = features["input_ids"], features["labels"]
        start = next((index for index, value in enumerate(labels) if value != IGNORE_INDEX), len(labels))
        expected = example["messages"][-1]["content"] + tokenizer.eos_token
        if (start == 0 or labels[start:] != ids[start:] or labels[:start] != [IGNORE_INDEX] * start
                or tokenizer.decode(labels[start:], skip_special_tokens=False, clean_up_tokenization_spaces=False) != expected):
            raise ValueError(f"Assistant-only mask failed on example {line}")
        lengths.append(len(ids))
        supervised_lengths.append(len(ids) - start)
    return {"records": len(entries), "max_tokens": max(lengths), "p95_tokens": sorted(lengths)[math.ceil(.95 * len(lengths)) - 1],
            "max_supervised_tokens": max(supervised_lengths)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--tokenizer", type=Path, help="local snapshot of the pinned Qwen tokenizer")
    args = parser.parse_args()
    config, train, validation, summary = verify_artifacts(args.output_dir)
    print(f"Verified {len(train)} train + {len(validation)} validation + {summary['excluded']} review records")
    if args.tokenizer is not None:
        from training.sft import load_tokenizer

        tokenizer = load_tokenizer(config, args.tokenizer)
        print(json.dumps({"train": verify_tokenization(train, tokenizer, config),
                          "validation": verify_tokenization(validation, tokenizer, config)}))


if __name__ == "__main__":
    main()
