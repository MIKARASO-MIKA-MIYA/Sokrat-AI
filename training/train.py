"""Run a one-update smoke test or the pinned two-T4 SFT/LoRA job."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

from training.collator import AssistantCollator
from training.modeling import attach_lora, load_base
from training.prepare import CONFIG
from training.settings import load_config, load_split, write_json
from training.sft import encode_for_sft, load_tokenizer


def gradient_accumulation(job: dict, world_size: int) -> int:
    micro = world_size * job["per_device_train_batch_size"]
    batch = job["effective_batch_size"]
    if micro < 1 or batch < micro or batch % micro:
        raise ValueError("Effective batch must be a positive multiple of world size times microbatch")
    return batch // micro


def finite_metrics(logs: dict) -> dict:
    numeric = {key: val for key, val in logs.items() if isinstance(val, (int, float))}
    invalid = [key for key, val in numeric.items() if not math.isfinite(val)]
    if invalid:
        raise FloatingPointError(f"Non-finite training metrics: {', '.join(invalid)}")
    return numeric


def journal_callback(folder: Path):
    from transformers import TrainerCallback

    class Journal(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            try:
                entry = finite_metrics(logs or {})
            except FloatingPointError:
                if state.is_world_process_zero:
                    write_json(folder / "failure.json", {"step": state.global_step,
                                                        "metrics": {key: str(value) for key, value in (logs or {}).items()}})
                raise
            if state.is_world_process_zero:
                with (folder / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                    line = {**entry, "step": state.global_step, "phase_seconds": time.perf_counter() - self.started}
                    handle.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")

        started = time.perf_counter()

    return Journal()


def gpu_for_rank(job: dict, local_rank: int):
    import torch

    if (not torch.cuda.is_available() or torch.cuda.device_count() != job["world_size"]
            or job["precision"] != "fp16" or "sm_75" not in torch.cuda.get_arch_list()):
        raise RuntimeError("Expected the CUDA FP16 wheel with sm_75 and two visible T4 GPUs")
    for index in range(torch.cuda.device_count()):
        if "T4" not in torch.cuda.get_device_name(index) or torch.cuda.get_device_capability(index) != (7, 5):
            raise RuntimeError("Choose GPU T4 x2 in Kaggle")
    torch.cuda.set_device(local_rank)
    torch.cuda.reset_peak_memory_stats(local_rank)
    return torch.cuda.get_device_properties(local_rank)


def encoded_splits(config: dict, tokenizer, *, smoke: bool, cpu: bool) -> tuple[list, list]:
    def encode(split: str):
        rows = load_split(config, split)
        if smoke:
            rows = sorted(rows, key=lambda row: sum(len(message["content"]) for message in row["messages"]))
            rows = rows[:1 if cpu else max(config["training"]["effective_batch_size"], 2)]
        return [encode_for_sft(row, tokenizer, config) for row in rows]

    return encode("train"), encode("validation")


def overfit_signal(history: list[dict]) -> dict:
    validation = [row["eval_loss"] for row in history if "eval_loss" in row]
    train = [row["loss"] for row in history if "loss" in row and "learning_rate" in row]
    if len(validation) < 2 or len(train) < 2:
        return {"assessed": False, "validation_loss_by_eval": validation}
    sample = min(5, len(train) // 2)
    initial, final = sum(train[:sample]) / sample, sum(train[-sample:]) / sample
    return {"assessed": True, "possible_overfit": validation[-1] > min(validation) and final < initial,
            "validation_loss_by_eval": validation, "early_training_loss": initial, "late_training_loss": final}


def training_args(config: dict, output: Path, *, smoke: bool, cpu: bool, world_size: int) -> dict:
    job = config["training"]
    return {
        "output_dir": str(output / "checkpoints"), "num_train_epochs": job["epochs"],
        "max_steps": job["smoke_steps"] if smoke else -1,
        "per_device_train_batch_size": 1 if cpu else job["per_device_train_batch_size"],
        "per_device_eval_batch_size": 1 if cpu else job["per_device_eval_batch_size"],
        "gradient_accumulation_steps": 1 if cpu else gradient_accumulation(job, world_size),
        "learning_rate": job["learning_rate"], "optim": job["optimizer"],
        "lr_scheduler_type": "constant" if smoke else job["scheduler"],
        **({"warmup_steps": 0} if smoke else {"warmup_ratio": job["warmup_ratio"]}),
        "max_grad_norm": job["max_grad_norm"], "seed": job["seed"], "data_seed": job["seed"],
        "fp16": not cpu, "bf16": False, "use_cpu": cpu,
        "gradient_checkpointing": not cpu, "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "ddp_find_unused_parameters": False, "ddp_backend": None if cpu else "nccl",
        "eval_strategy": "no" if smoke else "epoch", "save_strategy": "no" if smoke else "epoch",
        "save_total_limit": 2, "load_best_model_at_end": not smoke,
        "metric_for_best_model": None if smoke else "eval_loss", "greater_is_better": False,
        "logging_steps": 1 if smoke else job["logging_steps"], "logging_first_step": True,
        "logging_nan_inf_filter": False, "prediction_loss_only": True,
        "report_to": [], "remove_unused_columns": False, "dataloader_num_workers": 0,
        "disable_tqdm": True, "skip_memory_metrics": True,
    }


def run(config: dict, output: Path, model_dir: Path | None, *, phase: str, cpu: bool) -> None:
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    smoke = phase == "smoke"
    if cpu and (not smoke or config["training"]["smoke_steps"] != 1):
        raise ValueError("CPU mode is limited to a single smoke-test update")
    job = config["training"]
    world, local_rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("LOCAL_RANK", "0"))
    if world != (1 if cpu else job["world_size"]):
        raise ValueError("Launch GPU training with torchrun --standalone --nproc_per_node=2")
    properties = None if cpu else gpu_for_rank(job, local_rank)
    if cpu:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    set_seed(job["seed"])
    args = TrainingArguments(**training_args(config, output, smoke=smoke, cpu=cpu, world_size=world))
    if args.process_index == 0:
        output.mkdir(parents=True, exist_ok=False)
    # TrainingArguments initializes the process group on GPU.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    tokenizer = load_tokenizer(config, model_dir)
    train_rows, val_rows = encoded_splits(config, tokenizer, smoke=smoke, cpu=cpu)
    model = load_base(config, model_dir=model_dir, dtype=torch.float32 if cpu else torch.float16)
    model.config.text_config.use_cache = False
    model, parameters = attach_lora(model, config)
    if args.process_index == 0:
        write_json(output / "configuration.json", config)
        write_json(output / "parameters.json", parameters)
        print({key: val for key, val in parameters.items() if key != "target_modules"}, flush=True)

    trainer = Trainer(model=model, args=args, train_dataset=train_rows, eval_dataset=val_rows,
                      data_collator=AssistantCollator(tokenizer.pad_token_id), processing_class=tokenizer,
                      callbacks=[journal_callback(output)])
    if not cpu:
        scaler = trainer.accelerator.scaler
        if scaler is None:
            raise RuntimeError("FP16 training did not initialize a GradScaler")
        scaler_state = scaler.state_dict()
        scaler_state["scale"] = job["fp16_initial_scale"]
        scaler.load_state_dict(scaler_state)
    started = time.perf_counter()
    outcome = trainer.train()
    elapsed = time.perf_counter() - started
    metrics = finite_metrics(outcome.metrics)
    history = [finite_metrics(row) for row in trainer.state.log_history]
    gradients = [row["grad_norm"] for row in history if "grad_norm" in row]
    if not gradients or not any(value > 0 for value in gradients):
        raise RuntimeError("No nonzero gradient was observed")
    if not any(torch.count_nonzero(param).item() for name, param in model.named_parameters() if ".lora_B." in name):
        raise RuntimeError("The LoRA B matrices were not updated")
    if smoke and trainer.state.global_step != job["smoke_steps"]:
        raise RuntimeError("Unexpected number of smoke-test optimizer updates")
    best_path = trainer.state.best_model_checkpoint
    if not smoke and (not best_path or not (Path(best_path) / "adapter_model.safetensors").is_file()):
        raise RuntimeError("The validation-selected checkpoint is missing")
    evaluation = finite_metrics(trainer.evaluate(metric_key_prefix="selected_eval"))
    if not smoke and not math.isclose(evaluation["selected_eval_loss"], trainer.state.best_metric,
                                      rel_tol=0.002, abs_tol=0.002):
        raise RuntimeError("The loaded best checkpoint does not reproduce its validation loss")
    if not smoke or cpu:
        trainer.save_model(str(output / "adapter"))

    vram = None
    if properties is not None:
        torch.cuda.synchronize(local_rank)
        vram = {"name": properties.name, "total_bytes": properties.total_memory,
                "max_allocated_bytes": torch.cuda.max_memory_allocated(local_rank),
                "max_reserved_bytes": torch.cuda.max_memory_reserved(local_rank)}
    write_json(output / f"rank-{args.process_index}.json", {"rank": args.process_index, "train_seconds": elapsed,
                                                          "gpu_vram": vram})
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        write_json(output / "result.json", {
            "phase": phase, "device": "cpu" if cpu else "cuda", "world_size": world,
            "prepared_splits": config["prepared_splits"], "training_rows_used": len(train_rows),
            "validation_rows_used": len(val_rows), "steps": trainer.state.global_step,
            "best_checkpoint": Path(best_path).name if best_path else None,
            "best_validation_loss": trainer.state.best_metric, "training": metrics, "validation": evaluation,
            "history": history, "overfit_check": overfit_signal(history),
            "workers": [json.loads((output / f"rank-{rank}.json").read_text(encoding="utf-8")) for rank in range(world)],
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="local snapshot of the pinned Qwen revision")
    parser.add_argument("--phase", choices=("smoke", "train"), required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    run(load_config(args.config), args.output, args.model_dir, phase=args.phase, cpu=args.cpu_smoke)


if __name__ == "__main__":
    main()
