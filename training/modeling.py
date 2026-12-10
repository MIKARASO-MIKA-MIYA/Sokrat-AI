"""Load the original multimodal checkpoint and attach LoRA strictly to text attention."""

from __future__ import annotations

from pathlib import Path

from training.settings import ARCHITECTURE


DECODER = "model.language_model.layers"
TEXT_LAYER = {"linear_attention": "linear_attn", "full_attention": "self_attn"}


def load_base(config: dict, *, model_dir: Path | None = None, dtype, loading_info: bool = False):
    from transformers import Qwen3_5ForConditionalGeneration

    location = str(model_dir) if model_dir else config["model_id"]
    revision = {"local_files_only": True} if model_dir else {"revision": config["model_revision"]}
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        location, dtype=dtype, attn_implementation="sdpa", use_safetensors=True,
        output_loading_info=True, **revision,
    )
    text = model.config.text_config
    if (type(model).__name__ != ARCHITECTURE or model.config.model_type != "qwen3_5"
            or text.hidden_size != 1024 or text.num_hidden_layers != 24):
        raise ValueError("Loaded checkpoint does not have the expected Qwen3.5-0.8B architecture")
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete checkpoint load: {info}")
    return (model, info) if loading_info else model


def attention_targets(model, config: dict) -> list[str]:
    from torch import nn

    modules = dict(model.named_modules())
    text = model.config.text_config
    if len(text.layer_types) != text.num_hidden_layers or DECODER not in modules:
        raise ValueError("Qwen text decoder structure has changed")
    targets = []
    for index, kind in enumerate(text.layer_types):
        prefix = f"{DECODER}.{index}.{TEXT_LAYER[kind]}"
        for projection in config["lora"][kind]:
            name = f"{prefix}.{projection}"
            if not isinstance(modules.get(name), nn.Linear):
                raise ValueError(f"Expected an actual text Linear at {name}")
            targets.append(name)
    if len(set(targets)) != len(targets) or not targets:
        raise ValueError("LoRA target list is empty or contains duplicates")
    return targets


def attach_lora(model, config: dict):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    modules = dict(model.named_modules())
    base_params = sum(param.numel() for param in model.parameters())
    targets = attention_targets(model, config)
    rank = config["lora"]["rank"]
    expected = sum(rank * (modules[name].in_features + modules[name].out_features) for name in targets)
    options = LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=config["lora"]["alpha"],
                         lora_dropout=config["lora"]["dropout"], bias="none", target_modules=targets,
                         base_model_name_or_path=config["model_id"], revision=config["model_revision"])
    wrapped = get_peft_model(model, options, autocast_adapter_dtype=True)
    active = [(name, param) for name, param in wrapped.named_parameters() if param.requires_grad]
    if (sum(param.numel() for _, param in active) != expected
            or any(f".{DECODER}." not in name or ".lora_" not in name or param.dtype != torch.float32
                   for name, param in active)):
        raise ValueError("Only the expected FP32 text LoRA matrices may receive gradients")
    # PEFT records model.name_or_path, which may point at a temporary local snapshot.
    wrapped.peft_config["default"].base_model_name_or_path = config["model_id"]
    wrapped.peft_config["default"].revision = config["model_revision"]
    return wrapped, {"base_parameters": base_params, "parameters_with_adapter": base_params + expected,
                     "trainable_parameters": expected, "trainable_fraction": expected / (base_params + expected),
                     "target_modules": targets, "visual_parameters_trainable": 0}


def load_adapter(model, config: dict, adapter_dir: Path, *, trainable: bool = False):
    from peft import PeftConfig, PeftModel
    from safetensors import safe_open

    adapter = PeftConfig.from_pretrained(str(adapter_dir), local_files_only=True)
    targets = set(attention_targets(model, config))
    # PEFT can minimize full names into suffixes when saving many targets. Expand
    # against the actual model so a suffix cannot silently reach the vision tower.
    suffixes = adapter.target_modules
    if not isinstance(suffixes, (list, set, tuple)):
        raise ValueError("Expected a list of LoRA module names or suffixes")
    expanded = {name for name, _ in model.named_modules()
                if any(name == suffix or name.endswith(f".{suffix}") for suffix in suffixes)}
    if (adapter.base_model_name_or_path != config["model_id"] or adapter.revision != config["model_revision"]
            or expanded != targets or adapter.r != config["lora"]["rank"]
            or adapter.lora_alpha != config["lora"]["alpha"]):
        raise ValueError("Adapter provenance or text targets differ from this run")
    weights = adapter_dir / "adapter_model.safetensors"
    expected = {f"base_model.model.{name}.lora_{side}.weight" for name in targets for side in ("A", "B")}
    with safe_open(weights, framework="pt", device="cpu") as handle:
        if set(handle.keys()) != expected:
            raise ValueError("Adapter tensors do not correspond exactly to the validated text targets")
    return PeftModel.from_pretrained(model, str(adapter_dir), local_files_only=True, is_trainable=trainable)
