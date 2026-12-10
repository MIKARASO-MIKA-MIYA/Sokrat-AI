from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from training.collator import AssistantCollator
from training.modeling import DECODER, load_adapter, load_base
from training.settings import hash_file, load_config, write_json
from training.sft import encode_for_sft, load_tokenizer
from training.stage08_data import PLAN
from training.train import finite_metrics, gpu_for_rank, journal_callback, overfit_signal, training_args
from training.validate import read_jsonl, validate_example, verify_no_overlap


def parent_report(adapter: Path, plan: dict, *, cpu_smoke: bool):
    weights = adapter / "adapter_model.safetensors"
    digest = hash_file(weights)
    state = adapter / "trainer_state.json"
    step = json.loads(state.read_text(encoding="utf-8"))["global_step"] if state.is_file() else None
    if not cpu_smoke and (digest != plan["parent_adapter_sha256"] or step not in (None, plan["parent_step"])):
        raise ValueError("Expected the v1 adapter selected at checkpoint-103")
    files = {filename: (adapter / filename).is_file()
             for filename in ("optimizer.pt", "scheduler.pt", "scaler.pt", "trainer_state.json")}
    return {"adapter_sha256": digest, "checkpoint_step": step, "state_files": files,
            "optimizer_load": "fresh", "optimizer_compatibility": "new dataset order and learning-rate schedule"}


def config_for_experiment(config, plan, name):
    overrides = plan["experiments"][name]
    if not 5e-6 <= overrides["learning_rate"] <= 5e-5 or overrides["epochs"] not in (1, 2, 3):
        raise ValueError("Stage 08 experiment exceeds the allowed learning rate or epoch budget")
    return {**config, "training": {**config["training"], **overrides, "seed": plan["seed"]}}


def experiments_data(config: dict, data: Path):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    report = json.loads((data / "audit.json").read_text(encoding="utf-8"))
    if report["source_sha256"] != config["source_sha256"] or report["plan_sha256"] != hash_file(PLAN):
        raise ValueError("Unexpected training-data provenance")
    if report["splits"]["anchor"]["sha256"] != config["prepared_splits"]["validation"]["sha256"]:
        raise ValueError("The historical validation anchor changed")
    names = ("train", "validation", "anchor")
    splits, sources = {}, {}
    for name in names:
        path = data / f"{name}.jsonl"
        index = report["splits"][name]
        if hash_file(path) != index["sha256"] or index["sha256"] != plan["prepared_sha256"][name]:
            raise ValueError(f"Dataset hash mismatch: {name}")
        splits[name] = read_jsonl(path)
        if len(splits[name]) != index["records"]:
            raise ValueError(f"Dataset row count mismatch: {name}")
        sources[name] = [validate_example(example, config) for example in splits[name]]
    verify_no_overlap(sources["train"], sources["validation"] + sources["anchor"])
    return splits, report["splits"]


def run(name, adapter: Path, data: Path, model_dir: Path, output: Path, *, smoke: bool, cpu_smoke: bool):
    import torch
    from torch.utils.data import SequentialSampler
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    class CurriculumTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            data_to_sample = self.train_dataset if train_dataset is None else train_dataset
            return SequentialSampler(data_to_sample)

    config = load_config()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    config = config_for_experiment(config, plan, name)
    report = parent_report(adapter, plan, cpu_smoke=cpu_smoke)
    job = config["training"]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if (cpu_smoke and not smoke) or world != (1 if cpu_smoke else job["world_size"]):
        raise ValueError("Use one CPU smoke update or launch both Kaggle T4 ranks")
    gpu = None if cpu_smoke else gpu_for_rank(job, local_rank)
    if cpu_smoke:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    set_seed(job["seed"])
    args = TrainingArguments(**training_args(config, output, smoke=smoke, cpu=cpu_smoke, world_size=world))
    if args.process_index == 0:
        output.mkdir(parents=True, exist_ok=False)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    tokenizer = load_tokenizer(config, model_dir)
    splits, provenance = experiments_data(config, data)
    if smoke:
        limit = 1 if cpu_smoke else job["effective_batch_size"]
        splits = {split: rows[:limit] for split, rows in splits.items()}
    encoded = {split: [encode_for_sft(row, tokenizer, config) for row in rows] for split, rows in splits.items()}
    model = load_base(config, model_dir=model_dir, dtype=torch.float32 if cpu_smoke else torch.float16)
    model.config.text_config.use_cache = False
    model = load_adapter(model, config, adapter, trainable=True)
    active = [(parameter_name, tensor) for parameter_name, tensor in model.named_parameters() if tensor.requires_grad]
    trainable = sum(tensor.numel() for _, tensor in active)
    if trainable != 11_028_480 or any(f".{DECODER}." not in parameter_name or ".lora_" not in parameter_name
                                     or tensor.dtype != torch.float32 for parameter_name, tensor in active):
        raise ValueError("Unexpected trainable parameters in the parent adapter")
    probe = [tensor.detach().clone() for parameter_name, tensor in active if ".lora_B." in parameter_name] if smoke else []
    callbacks = [journal_callback(output)]
    if not smoke:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=plan["early_stopping_patience"],
                                               early_stopping_threshold=plan["early_stopping_threshold"]))
    trainer = CurriculumTrainer(model=model, args=args, train_dataset=encoded["train"], eval_dataset=encoded["validation"],
                                data_collator=AssistantCollator(tokenizer.pad_token_id), processing_class=tokenizer,
                                callbacks=callbacks)
    if not cpu_smoke:
        scaler = trainer.accelerator.scaler
        if scaler is None:
            raise RuntimeError("FP16 training needs GradScaler")
        scaler.load_state_dict({**scaler.state_dict(), "scale": job["fp16_initial_scale"]})
    started = time.perf_counter()
    training = finite_metrics(trainer.train().metrics)
    elapsed = time.perf_counter() - started
    history = [finite_metrics(entry) for entry in trainer.state.log_history]
    if not any(entry.get("grad_norm", 0) > 0 for entry in history):
        raise RuntimeError("No nonzero gradient was logged")
    if smoke:
        updated = [tensor for parameter_name, tensor in active if ".lora_B." in parameter_name]
        if trainer.state.global_step != 1 or all(torch.equal(old.to(new.device), new) for old, new in zip(probe, updated, strict=True)):
            raise RuntimeError("The smoke test did not perform a real adapter update")
    best = trainer.state.best_model_checkpoint
    selected = finite_metrics(trainer.evaluate(metric_key_prefix="selected"))
    if not smoke and (not best or not math.isclose(selected["selected_loss"], trainer.state.best_metric,
                                                   rel_tol=0.002, abs_tol=0.002)):
        raise RuntimeError("Selected checkpoint does not reproduce the validation metric")
    trainer.save_model(str(output / "adapter"))
    anchor = finite_metrics(trainer.evaluate(eval_dataset=encoded["anchor"], metric_key_prefix="anchor"))
    anchor_delta = None
    if not smoke:
        model.load_adapter(str(adapter), adapter_name="control", is_trainable=False, local_files_only=True)
        model.set_adapter("control")
        control = finite_metrics(trainer.evaluate(eval_dataset=encoded["anchor"], metric_key_prefix="control"))
        anchor_delta = anchor["anchor_loss"] - control["control_loss"]
    rank_report = {"seconds": elapsed, "gpu": None if gpu is None else gpu.name,
                   "peak_allocated_bytes": None if gpu is None else torch.cuda.max_memory_allocated(local_rank),
                   "peak_reserved_bytes": None if gpu is None else torch.cuda.max_memory_reserved(local_rank)}
    write_json(output / f"rank-{args.process_index}.json", rank_report)
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        write_json(output / "result.json", {"experiment": name, "smoke": smoke, "cpu": cpu_smoke, "world_size": world,
                                              "steps": trainer.state.global_step, "parent": report, "splits": provenance,
                                              "trainable_parameters": trainable, "training": training, "history": history,
                                              "best_checkpoint": Path(best).name if best else None,
                                              "selected_validation_loss": selected["selected_loss"], "anchor": anchor,
                                              "anchor_loss_delta": anchor_delta,
                                              "eligible": anchor_delta is not None and anchor_delta <= plan["max_anchor_loss_increase"],
                                              "overfit": overfit_signal(history), "config": job})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    run(args.experiment, args.adapter, args.data, args.model_dir, args.output, smoke=args.smoke, cpu_smoke=args.cpu_smoke)


if __name__ == "__main__":
    main()
