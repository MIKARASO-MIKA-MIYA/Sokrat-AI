"""Compare base and best-adapter generations on a paired bilingual validation sample."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

from training.modeling import load_adapter, load_base
from training.prepare import CONFIG
from training.quality import (CONFIRMATION, HYPOTHESIS, TARGET_FIELDS, folded, has_bad_unicode,
                              has_language, leak_reasons, same_answer, target_errors)
from training.settings import load_config, load_split, write_json
from training.sft import TURN_END, load_tokenizer
from training.validate import safe_json


METRICS = ("valid_json", "valid_contract", "language_matches", "detected_leak", "encoding_issue",
           "repetition", "diagnosis_status_matches", "reasoning_or_control_token")


def paired_sample(entries: list[dict], count: int, seed: int) -> list[dict]:
    groups = defaultdict(list)
    for i, example in enumerate(entries, 1):
        user = json.loads(example["messages"][1]["content"])
        groups[user["subject"], user["language"]].append((i, example, user))
    rng = random.Random(seed)
    result = []
    for key in sorted(groups):
        group = groups[key]
        if len(group) < count:
            raise ValueError(f"Validation sample quota exceeds group {key}")
        rng.shuffle(group)
        result.extend({"validation_line": i, "example": example, "input": user} for i, example, user in group[:count])
    return result


def has_repetition(text: str) -> bool:
    words = re.findall(r"\w+", folded(text))
    ngrams = Counter(zip(words, words[1:], words[2:], words[3:]))
    return any(count >= 3 for count in ngrams.values())


def assess(raw: str, user: dict) -> dict:
    try:
        response = safe_json(raw.strip())
    except ValueError:
        response = None
    valid_json = isinstance(response, dict) and set(response) == set(TARGET_FIELDS)
    lang = user["language"]
    reasons = target_errors(response, lang) if valid_json else ["expected_one_json_object_with_three_keys"]
    full_text = raw
    can_probe_structured = (valid_json and isinstance(response["diagnosis"], str)
                            and isinstance(response["check_question"], str)
                            and isinstance(response["hint_steps"], list)
                            and all(isinstance(step, str) for step in response["hint_steps"]))
    probe = response if can_probe_structured else {"diagnosis": raw, "hint_steps": [], "check_question": ""}
    leak = leak_reasons(probe, user["correct_answer"], user["task"])
    correct = same_answer(user["student_answer"], user["correct_answer"])
    prefix = CONFIRMATION[lang] if correct else HYPOTHESIS[lang]
    diagnosed = can_probe_structured and response["diagnosis"].startswith(prefix)
    duplicate_hints = can_probe_structured and len(set(map(folded, response["hint_steps"]))) < len(response["hint_steps"])
    control_token = any(marker in raw for marker in ("<think>", "</think>", "<|"))
    return {
        "valid_json": valid_json, "valid_contract": not reasons and not control_token,
        "language_matches": has_language(full_text, lang), "detected_leak": bool(leak),
        "encoding_issue": has_bad_unicode(full_text) or "<unk>" in full_text,
        "repetition": has_repetition(full_text) or duplicate_hints, "diagnosis_status_matches": diagnosed,
        "reasoning_or_control_token": control_token, "contract_findings": reasons, "leak_findings": leak,
    }


def summarize(rows: list[dict]) -> dict:
    groups = {"all": rows, **{lang: [row for row in rows if row["input"]["language"] == lang] for lang in ("ru", "kk")}}
    return {group: {"records": len(values), **{metric: sum(bool(row["checks"][metric]) for row in values)
                                            for metric in METRICS}} for group, values in groups.items()}


def deltas(baseline: dict, tuned: dict) -> dict:
    negative = {"detected_leak", "encoding_issue", "repetition", "reasoning_or_control_token"}
    return {language: {"changes": {key: tuned[language][key] - baseline[language][key] for key in METRICS},
                       "regressions": [key for key in METRICS
                                       if (tuned[language][key] - baseline[language][key]) * (1 if key in negative else -1) > 0]}
            for language in baseline}


def generate(model, tokenizer, config: dict, sample: list[dict], device: str, limit: int) -> list[dict]:
    import torch

    rows = []
    with torch.inference_mode():
        for record in sample:
            messages = record["example"]["messages"]
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=config["enable_thinking"])
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
            length = inputs["input_ids"].shape[1]
            start = time.perf_counter()
            sequence = model.generate(**inputs, max_new_tokens=limit, do_sample=False, use_cache=True,
                                      eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            tokens = sequence[0, length:]
            raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            raw = raw.rstrip().removesuffix(TURN_END).rstrip()
            rows.append({"validation_line": record["validation_line"], "input": record["input"],
                         "reference": json.loads(messages[-1]["content"]), "generation": raw,
                         "generated_tokens": len(tokens), "seconds": time.perf_counter() - start,
                         "checks": assess(raw, record["input"])})
    return rows


def run(config: dict, adapter: Path, model_dir: Path | None, output: Path, *, cpu_smoke: bool) -> None:
    import torch
    from transformers import set_seed

    device = "cpu" if cpu_smoke else "cuda:0"
    if not cpu_smoke and not torch.cuda.is_available():
        raise RuntimeError("Generation evaluation requires CUDA, or explicit --cpu-smoke")
    if cpu_smoke:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    set_seed(config["training"]["seed"])
    model = load_base(config, model_dir=model_dir, dtype=torch.float32 if cpu_smoke else torch.float16)
    model = load_adapter(model, config, adapter).to(device).eval()
    tokenizer = load_tokenizer(config, model_dir)
    sample = paired_sample(load_split(config, "validation"), config["generation"]["per_subject_language"],
                           config["training"]["seed"])
    if cpu_smoke:
        sample = [next(row for row in sample if row["input"]["language"] == lang) for lang in ("ru", "kk")]
    limit = 12 if cpu_smoke else config["generation"]["max_new_tokens"]
    with model.disable_adapter():
        base = generate(model, tokenizer, config, sample, device, limit)
    tuned = generate(model, tokenizer, config, sample, device, limit)
    baseline, selected = summarize(base), summarize(tuned)
    write_json(output, {"mode": "cpu_interface_smoke" if cpu_smoke else "paired_validation_generation",
                        "max_new_tokens": limit, "validation_sha256": config["prepared_splits"]["validation"]["sha256"],
                        "base": baseline, "adapter": selected, "comparison": deltas(baseline, selected),
                        "base_examples": base, "adapter_examples": tuned})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    run(load_config(args.config), args.adapter, args.model_dir, args.output, cpu_smoke=args.cpu_smoke)


if __name__ == "__main__":
    main()
