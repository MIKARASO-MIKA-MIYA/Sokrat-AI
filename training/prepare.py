"""Build deterministic, topic-disjoint Qwen SFT splits from data/train.csv."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

from training.feedback import TOPICS, loop_hints, raster_question
from training.quality import (CONFIRMATION, FIELDS, GRAPH_QUESTIONS, HYPOTHESIS, LANGUAGES, SUBJECTS,
                              folded, has_bad_unicode, has_language, leak_reasons, same_answer,
                              split_hints, target_errors, task_key, template_key)
from training.source_checks import source_reasons


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name("config.json")
SOURCE = ROOT / "data" / "train.csv"
OUTPUT = ROOT / "data" / "prepared"
CSV_FIELDS = {"id", "topic", "level", "is_correct", "error_type", "ref_diagnosis", "ref_hints", "ref_check", *FIELDS}


def json_string(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def load_source(config: dict) -> tuple[list[dict], str]:
    data = SOURCE.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != config["source_sha256"]:
        raise ValueError("data/train.csv does not match the pinned SHA-256")
    with io.StringIO(data.decode("utf-8"), newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if set(reader.fieldnames or ()) != CSV_FIELDS or len(reader.fieldnames) != len(CSV_FIELDS):
            raise ValueError("Unexpected train.csv columns")
        rows = list(reader)
    if len(rows) != config["source_rows"] or any(set(row) != CSV_FIELDS or None in row.values() for row in rows):
        raise ValueError("Unexpected train.csv row count or malformed CSV fields")
    return rows, digest


def input_record(row: dict) -> dict:
    return {field: row[field] for field in FIELDS}


def duplicates(rows: list[dict]) -> dict[str, set[str]]:
    ids = Counter(row["id"] for row in rows)
    problems = defaultdict(set)
    conditions = defaultdict(list)
    inputs = defaultdict(list)
    for row in rows:
        condition = (row["subject"], row["language"], task_key(row["task"]))
        conditions[condition].append(row)
        inputs[(*condition, folded(row["student_answer"]))].append(row)
        if ids[row["id"]] > 1:
            problems[row["id"]].add("duplicate_id")
    for variants in conditions.values():
        first = variants[0]["correct_answer"]
        if any(not same_answer(first, row["correct_answer"]) for row in variants[1:]):
            for row in variants:
                problems[row["id"]].add("conflicting_task_answers")
    for variants in inputs.values():
        first, *rest = variants
        fields = ("is_correct", "error_type", "ref_diagnosis", "ref_hints", "ref_check")
        if any(tuple(row[field] for field in fields) != tuple(first[field] for field in fields) for row in rest):
            for row in variants:
                problems[row["id"]].add("conflicting_duplicate_labels")
        else:
            for row in rest:
                problems[row["id"]].add("duplicate_input")
    return problems


def row_problems(row: dict) -> list[str]:
    errors = []
    if any(not row[key].strip() for key in CSV_FIELDS - {"error_type"}):
        errors.append("empty_source_field")
    if any(has_bad_unicode(value) for value in row.values()):
        errors.append("invalid_source_unicode")
    if row["subject"] not in SUBJECTS or row["language"] not in LANGUAGES or row["topic"] not in TOPICS:
        errors.append("unknown_source_category")
    if not row["id"].isascii() or not row["id"].isdecimal():
        errors.append("invalid_source_id")
    if row["is_correct"] not in {"true", "false"}:
        errors.append("invalid_correctness_label")
    if any(token in row[field] for field in FIELDS for token in ("<|", "<think>", "</think>")):
        errors.append("chat_control_token_in_source")
    return errors


def build_target(row: dict) -> tuple[dict, list[str]]:
    lang = row["language"]
    ru, kk, _ = TOPICS[row["topic"]]
    if row["is_correct"] == "true":
        diagnosis = CONFIRMATION[lang] + (ru if lang == "ru" else kk)
        changes = ["correct_answer_confirmed_without_method_attribution"]
    else:
        reference = row["ref_diagnosis"].strip()
        diagnosis = HYPOTHESIS[lang] + reference[:1].lower() + reference[1:]
        changes = ["diagnosis_framed_as_hypothesis"]
    raw_hints = row["ref_hints"]
    hints = split_hints(raw_hints)
    if len(raw_hints.split("|")) != len(hints):
        changes.append("mathematical_bars_preserved")
    question = row["ref_check"].strip()
    if row["topic"] == "подсчёт числа операций в циклах" and row["is_correct"] == "true":
        hints = loop_hints(row["task"], lang)
        changes.append("loop_hints_matched_to_code")
    if row["topic"] == "объём растрового изображения":
        revised_question = raster_question(row["task"], question, lang)
        if revised_question != question:
            changes.append("inconsistent_palette_question_rephrased")
            question = revised_question
    if question in GRAPH_QUESTIONS:
        question = GRAPH_QUESTIONS[question]
        changes.append("instruction_converted_to_question")
    return {"diagnosis": diagnosis, "hint_steps": hints, "check_question": question}, changes


def feedback_problems(row: dict) -> list[str]:
    expected = TOPICS[row["topic"]][2].split()
    actual = row["error_type"]
    if (row["is_correct"] == "true" and actual) or (row["is_correct"] == "false" and actual not in expected):
        return ["inconsistent_diagnosis_tag"]
    if not has_language(row["task"], row["language"]) or not has_language(row["ref_diagnosis"], row["language"]):
        # Short Kazakh clauses can lack distinctive letters; use reference prose as additional evidence.
        if not (has_language(row["task"], row["language"])
                and has_language(" ".join(row[k] for k in ("ref_diagnosis", "ref_hints", "ref_check")), row["language"])):
            return ["suspicious_reference_language"]
    if same_answer(row["student_answer"], row["correct_answer"]) != (row["is_correct"] == "true"):
        return ["correctness_label_conflicts_with_answers"]
    return []


def curate(rows: list[dict], config: dict) -> tuple[list[tuple[dict, dict]], list[dict], dict]:
    accepted, review = [], []
    applied, encountered = Counter(), Counter()
    source_checks, raw_leaks = Counter(), Counter()
    duplicates_by_id = duplicates(rows)
    for row in rows:
        structural = row_problems(row)
        reasons = structural.copy()
        reasons.extend(sorted(duplicates_by_id.get(row["id"], set())))
        if not structural:
            independent = source_reasons(row)
            source_checks.update(independent or ["recalculation_passed"])
            reasons.extend(independent)
            reasons.extend(feedback_problems(row))
            target, changes = build_target(row)
            encountered.update(changes)
            raw_target = {"diagnosis": row["ref_diagnosis"], "hint_steps": split_hints(row["ref_hints"]),
                          "check_question": row["ref_check"]}
            raw_leaks.update(leak_reasons(raw_target, row["correct_answer"], row["task"]))
            validation = target_errors(target, row["language"])
            reasons.extend(validation)
            if not validation:
                reasons.extend(leak_reasons(target, row["correct_answer"], row["task"]))
        if reasons:
            review.append({"id": row["id"], "subject": row["subject"], "language": row["language"],
                           "topic": row["topic"], "is_correct": row["is_correct"], "error_type": row["error_type"],
                           "reasons": sorted(set(reasons))})
        else:
            applied.update(changes)
            message = {"messages": [
                {"role": "system", "content": config["system_prompt"]},
                {"role": "user", "content": json_string(input_record(row))},
                {"role": "assistant", "content": json_string(target)},
            ]}
            accepted.append((row, message))
    stats = {"repairs_applied": dict(applied), "repairs_considered": dict(encountered), "raw_reference_leak_flags": dict(raw_leaks),
             "source_recalculations": dict(source_checks),
             "review_reasons": dict(Counter(reason for record in review for reason in record["reasons"]))}
    return accepted, review, stats


def topic_groups(items: list[tuple[dict, dict]]) -> list[list[tuple[dict, dict]]]:
    owners = defaultdict(list)
    parents = {}

    def root(key: str) -> str:
        while parents[key] != key:
            key = parents[key]
        return key

    for row, _ in items:
        topic = row["topic"]
        parents[topic] = topic
        owners[template_key(row["task"])].append(topic)
    for topics in owners.values():
        for topic in topics[1:]:
            parents[root(topic)] = root(topics[0])
    joined = defaultdict(list)
    for row, example in items:
        joined[root(row["topic"])].append((row, example))
    return [joined[key] for key in sorted(joined)]


def split_groups(items: list[tuple[dict, dict]], seed: int, fraction: float) -> tuple[list, list]:
    grouped = defaultdict(list)
    for group in topic_groups(items):
        subjects = {row["subject"] for row, _ in group}
        if len(subjects) != 1:
            raise ValueError("A task family crosses subjects; review group assignments before splitting")
        grouped[subjects.pop()].append(group)
    rng = random.Random(seed)
    training, validation = [], []
    for subject in SUBJECTS:
        groups = grouped[subject]
        rng.shuffle(groups)
        profiles = [Counter(row["language"] for row, _ in group) for group in groups]
        totals = sum(profiles, Counter())
        if not all(totals[lang] >= 2 for lang in LANGUAGES):
            raise ValueError(f"Insufficient bilingual rows for subject {subject}")
        best = None
        best_error = float("inf")
        for size in range(1, len(groups)):
            for selection in itertools.combinations(range(len(groups)), size):
                counts = sum((profiles[idx] for idx in selection), Counter())
                if not all(0 < counts[lang] < totals[lang] for lang in LANGUAGES):
                    continue
                error = sum((counts[lang] / totals[lang] - fraction) ** 2 for lang in LANGUAGES)
                if error < best_error:
                    best, best_error = selection, error
        if best is None:
            raise ValueError(f"No bilingual topic-disjoint split for {subject}")
        for i, group in enumerate(groups):
            (validation if i in best else training).extend(group)
    rng.shuffle(training)
    rng.shuffle(validation)
    return training, validation


def distribution(rows: list[dict]) -> dict:
    counts = {key: dict(Counter(row[key] for row in rows)) for key in ("subject", "language", "topic", "is_correct")}
    counts["error_type"] = dict(Counter(row["error_type"] for row in rows if row["error_type"]))
    counts["subject_language"] = dict(Counter(f"{row['subject']}/{row['language']}" for row in rows))
    return counts


def build() -> tuple[dict, list[tuple[dict, dict]], list[tuple[dict, dict]], list[dict], dict]:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not 0 < config["validation_fraction"] < 1:
        raise ValueError("Invalid validation fraction")
    rows, source_sha = load_source(config)
    accepted, review, metrics = curate(rows, config)
    train, validation = split_groups(accepted, config["seed"], config["validation_fraction"])
    summary = {
        "source": "data/train.csv", "source_sha256": source_sha, "seed": config["seed"],
        "validation_fraction_requested": config["validation_fraction"], "processed": len(rows),
        "accepted": len(accepted), "excluded": len(review),
        "exact_task_duplicates": len(rows) - len({(r["subject"], r["language"], task_key(r["task"])) for r in rows}),
        "numeric_templates": len({(r["subject"], r["language"], template_key(r["task"])) for r in rows}),
        "missing_source_fields": {field: sum(not r[field].strip() for r in rows) for field in sorted(CSV_FIELDS)},
        "raw_distributions": distribution(rows),
        **metrics,
        "splits": {name: {"records": len(split), **distribution([row for row, _ in split])}
                   for name, split in (("train", train), ("validation", validation))},
    }
    return config, train, validation, review, summary


def write_jsonl(path: Path, entries) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(json_string(entry) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    _, train, validation, review, summary = build()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = ("train.jsonl", "validation.jsonl", "review.jsonl", "summary.json")
    # A normal sibling directory inherits the output ACL on Windows.
    staging = args.output_dir / f".prepare-{uuid4().hex}"
    staging.mkdir()
    try:
        write_jsonl(staging / "train.jsonl", (example for _, example in train))
        write_jsonl(staging / "validation.jsonl", (example for _, example in validation))
        write_jsonl(staging / "review.jsonl", review)
        (staging / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8", newline="\n")
        for name in names:
            (staging / name).replace(args.output_dir / name)
    finally:
        for name in names:
            (staging / name).unlink(missing_ok=True)
        staging.rmdir()
    print(f"Processed {summary['processed']}: train={len(train)} validation={len(validation)} review={len(review)}")


if __name__ == "__main__":
    main()
