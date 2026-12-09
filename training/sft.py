"""Tokenize the official Qwen chat and mask every token outside the assistant target."""

from __future__ import annotations

import json
from pathlib import Path


NON_THINKING_HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
TURN_END = "<|im_end|>"
IGNORE_INDEX = -100


def load_tokenizer(config: dict, local_path: Path | None = None):
    from transformers import AutoTokenizer

    if local_path is not None:
        return AutoTokenizer.from_pretrained(str(local_path), local_files_only=True, trust_remote_code=False)
    return AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"], trust_remote_code=False)


def encode_for_sft(example: dict, tokenizer, config: dict) -> dict[str, list[int]]:
    if (config["enable_thinking"] is not False or config["loss"] != "assistant_only"
            or config["ignore_index"] != IGNORE_INDEX):
        raise ValueError("Expected non-thinking Qwen with assistant-only targets")
    messages = example["messages"]
    answer = messages[-1]["content"]
    if [message["role"] for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Expected system, user and assistant")
    if (not isinstance(json.loads(answer), dict) or any(tag in answer for tag in ("<|", "<think>", "</think>"))
            or tokenizer.eos_token != TURN_END):
        raise ValueError("Expected plain JSON and the Qwen end-of-turn token")

    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                             enable_thinking=False)
    if not prefix.endswith(NON_THINKING_HEADER) or rendered != prefix + answer + TURN_END + "\n":
        raise ValueError("Pinned Qwen chat template does not preserve the non-thinking prefix")

    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    assistant_ids = tokenizer.encode(answer + TURN_END, add_special_tokens=False)
    ids = prompt_ids + assistant_ids
    if ids != tokenizer.encode(rendered.removesuffix("\n"), add_special_tokens=False):
        raise ValueError("Qwen tokenizer changed tokenization across the assistant boundary")
    if len(ids) > config["max_length"]:
        raise ValueError(f"Sequence of {len(ids)} tokens exceeds max_length, refusing to truncate")
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [IGNORE_INDEX] * len(prompt_ids) + assistant_ids}


def pad_features(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, list[list[int]]]:
    """Right-pad encoded examples, leaving prompt and padding outside the loss."""
    width = max(len(example["input_ids"]) for example in batch)
    values = {"input_ids": pad_token_id, "attention_mask": 0, "labels": IGNORE_INDEX}
    return {field: [example[field] + [value] * (width - len(example[field])) for example in batch]
            for field, value in values.items()}
