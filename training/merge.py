"""Merge pinned LoRA into the original Qwen hierarchy and verify the merged logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.modeling import load_adapter, load_base
from training.prepare import CONFIG
from training.settings import ARCHITECTURE, hash_file, load_config, write_json
from training.sft import load_tokenizer


def check_saved_model(folder: Path) -> list[Path]:
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("architectures") != [ARCHITECTURE] or not config.get("vision_config"):
        raise ValueError("Merged checkpoint changed the original architecture")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if not (folder / name).is_file():
            raise ValueError(f"Missing merged tokenizer asset: {name}")
    files = sorted(folder.glob("*.safetensors"))
    if not files or any(not file.stat().st_size for file in files):
        raise ValueError("Merged safetensors weights are missing or empty")
    return files


def run(config: dict, adapter: Path, output: Path, model_dir: Path | None) -> None:
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    base = load_base(config, model_dir=model_dir, dtype=torch.float32)
    base_count = sum(parameter.numel() for parameter in base.parameters())
    with_adapter = load_adapter(base, config, adapter).eval()
    tokenizer = load_tokenizer(config, model_dir)
    inputs = tokenizer("Как проверить решение?", add_special_tokens=False, return_tensors="pt")
    with torch.inference_mode():
        before = with_adapter(**inputs, use_cache=False, logits_to_keep=1).logits.float()
    merged = with_adapter.merge_and_unload(safe_merge=True).eval()
    merged_count = sum(parameter.numel() for parameter in merged.parameters())
    if merged_count != base_count or any(".lora_" in name for name, _ in merged.named_parameters()):
        raise ValueError("Merging changed the base parameter count or left separate adapters")
    with torch.inference_mode():
        after = merged(**inputs, use_cache=False, logits_to_keep=1).logits.float()
        torch.testing.assert_close(before, after, atol=0.002, rtol=0.002)
        difference = (before - after).abs().max().item()
    output.mkdir(parents=True, exist_ok=False)
    merged.config.text_config.use_cache = True
    merged.config.text_config.eos_token_id = tokenizer.eos_token_id
    merged.config.text_config.pad_token_id = tokenizer.pad_token_id
    merged.generation_config.eos_token_id = tokenizer.eos_token_id
    merged.generation_config.pad_token_id = tokenizer.pad_token_id
    merged.to(dtype=torch.float16)
    for name, parameter in merged.named_parameters():
        if not torch.isfinite(parameter).all().item():
            raise FloatingPointError(f"F16 overflow in {name}")
    merged.save_pretrained(str(output), safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(str(output))
    weights = check_saved_model(output)
    write_json(output / "merge_report.json", {
        "architecture": ARCHITECTURE, "base_parameters": base_count,
        "merged_parameters": merged_count, "merge_dtype": "float32", "saved_dtype": "float16",
        "base_revision": config["model_revision"], "adapter_sha256": hash_file(adapter / "adapter_model.safetensors"),
        "max_logit_delta_before_f16_cast": difference,
        "weights": [{"name": file.name, "bytes": file.stat().st_size, "sha256": hash_file(file)} for file in weights],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    run(load_config(args.config), args.adapter, args.output, args.model_dir)


if __name__ == "__main__":
    main()
