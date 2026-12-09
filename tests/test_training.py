import ast
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from training.collator import AssistantCollator
from training.evaluate import assess, deltas, paired_sample, summarize
from training.export import GGUF_TYPES, source_commit
from training.modeling import DECODER, attention_targets, load_adapter
from training.prepare import ROOT
from training.settings import MODEL_ID, load_config, load_split
from training.train import finite_metrics, gradient_accumulation, overfit_signal, training_args


def request(language="ru", subject="math"):
    return {"subject": subject, "language": language, "task": "Сравни два выражения.",
            "correct_answer": "13", "student_answer": "13"}


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_ddp_batch_and_validation_checkpoint(self):
        job = self.config["training"]
        self.assertEqual(self.config["model_id"], MODEL_ID)
        self.assertEqual(gradient_accumulation(job, 2), 8)
        kwargs = training_args(self.config, Path("unused"), smoke=False, cpu=False, world_size=2)
        self.assertEqual(kwargs["num_train_epochs"], 3)
        self.assertTrue(kwargs["fp16"])
        self.assertEqual(kwargs["eval_strategy"], "epoch")
        self.assertEqual(kwargs["metric_for_best_model"], "eval_loss")
        self.assertTrue(kwargs["load_best_model_at_end"])
        self.assertEqual(kwargs["warmup_ratio"], 0.05)
        with self.assertRaisesRegex(ValueError, "multiple"):
            gradient_accumulation(dict(job, effective_batch_size=15), 2)

    def test_one_step_smoke_has_a_nonzero_learning_rate(self):
        kwargs = training_args(self.config, Path("unused"), smoke=True, cpu=True, world_size=1)
        self.assertEqual(kwargs["max_steps"], 1)
        self.assertEqual(kwargs["warmup_steps"], 0)
        self.assertEqual(kwargs["lr_scheduler_type"], "constant")
        self.assertGreater(kwargs["learning_rate"], 0)
        self.assertFalse(kwargs["load_best_model_at_end"])

    def test_non_finite_metrics_and_overfitting(self):
        self.assertEqual(finite_metrics({"loss": 2.1, "label": "epoch"}), {"loss": 2.1})
        for value in (float("nan"), float("inf")):
            with self.assertRaises(FloatingPointError):
                finite_metrics({"grad_norm": value})
        timeline = [{"loss": 3, "learning_rate": 0.001}, {"eval_loss": 1},
                    {"loss": 2, "learning_rate": 0.001}, {"eval_loss": 1.5}]
        self.assertTrue(overfit_signal(timeline)["possible_overfit"])
        self.assertFalse(overfit_signal(timeline[:2])["assessed"])

    def test_only_pinned_prepared_splits_are_loaded(self):
        self.assertEqual(len(load_split(self.config, "train")), 1634)
        self.assertEqual(len(load_split(self.config, "validation")), 353)
        with self.assertRaisesRegex(ValueError, "Only the prepared"):
            load_split(self.config, "check")
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "train.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_split(self.config, "train", Path(temp))

    def test_llama_source_and_exports_are_pinned(self):
        spec = self.config["export"]
        self.assertEqual(spec["llama_tag"], "b13075")
        self.assertEqual(set(spec["quantizations"]), set(GGUF_TYPES))
        self.assertRegex(spec["ubuntu_cpu_archive_sha256"], r"^[a-f0-9]{64}$")
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / ".git").mkdir()
            head = directory / ".git" / "HEAD"
            head.write_text(spec["llama_commit"] + "\n", encoding="ascii")
            self.assertEqual(source_commit(directory, spec["llama_commit"]), spec["llama_commit"])
            head.write_text("ref: refs/heads/example\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "detached"):
                source_commit(directory, spec["llama_commit"])

    def test_every_notebook_code_cell_compiles_without_preset_outputs(self):
        notebook = json.loads((ROOT / "kaggle" / "train_model.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        scripts = []
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                scripts.append(source)
                ast.parse(source, filename=cell["id"])
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
        workflow = "\n".join(scripts)
        for command in ("training.validate", "training.train", "training.evaluate", "training.merge", "training.export",
                        "--nproc_per_node=2", 'train_phase("smoke")', 'train_phase("train")'):
            self.assertIn(command, workflow)


class GenerationTests(unittest.TestCase):
    def test_strict_json_and_language(self):
        target = {"diagnosis": "Ответ верный. Сравниваются величины.",
                  "hint_steps": ["Запиши известные величины.", "Сравни обе записи."],
                  "check_question": "Что произойдёт при изменении одной величины?"}
        response = json.dumps(target, ensure_ascii=False)
        good = assess(response, request())
        self.assertTrue(good["valid_contract"])
        self.assertTrue(good["diagnosis_status_matches"])
        self.assertFalse(assess(f"```json\n{response}\n```", request())["valid_json"])
        self.assertFalse(assess(response, request("kk"))["language_matches"])

    def test_leak_and_encoding_also_reported_on_malformed_output(self):
        result = assess("Ответ: 9 + 4.\nНеполный текст \ufffd", request())
        self.assertTrue(result["detected_leak"])
        self.assertTrue(result["encoding_issue"])
        self.assertFalse(result["valid_contract"])

    def test_repetition_and_regressions_by_language(self):
        base = assess("Проверь условие.", request())
        output = ("Сравни число с данными. " * 4) + " Ответ: 13."
        tuned = assess(output, request())
        self.assertTrue(tuned["repetition"])
        baseline = summarize([{"input": request(), "checks": base}])
        final = summarize([{"input": request(), "checks": tuned}])
        self.assertEqual(set(deltas(baseline, final)["ru"]["regressions"]), {"detected_leak", "repetition"})

    def test_validation_sample_is_paired_and_balanced(self):
        config = load_config()
        entries = load_split(config, "validation")
        sample = paired_sample(entries, 3, 42)
        self.assertEqual(sample, paired_sample(entries, 3, 42))
        self.assertEqual(len({row["validation_line"] for row in sample}), 24)
        for lang in ("ru", "kk"):
            self.assertEqual(sum(row["input"]["language"] == lang for row in sample), 12)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is tested in the pinned training environment")
class TensorTests(unittest.TestCase):
    def test_collator_preserves_neg_100_and_masks_right_padding(self):
        example = {"input_ids": [12, 13, 14], "attention_mask": [1, 1, 1], "labels": [-100, 13, 14]}
        batch = AssistantCollator(0)([example])
        self.assertEqual(batch["input_ids"].tolist(), [[12, 13, 14, 0, 0, 0, 0, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 0, 0, 0, 0, 0]])
        self.assertEqual(batch["labels"].tolist(), [[-100, 13, 14, -100, -100, -100, -100, -100]])
        with self.assertRaisesRegex(ValueError, "assistant suffix"):
            AssistantCollator(0)([dict(example, labels=[-100, 14, 14])])

    @unittest.skipUnless(importlib.util.find_spec("peft"), "PEFT is tested in the pinned training environment")
    def test_adapter_suffix_cannot_expand_into_vision(self):
        from torch import nn

        model = nn.Module()
        model.model = nn.Module()
        model.model.language_model = nn.Module()
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(4, 4)
        model.model.language_model.layers = nn.ModuleList([layer])
        model.model.visual = nn.Module()
        model.model.visual.q_proj = nn.Linear(4, 4)
        model.config = SimpleNamespace(text_config=SimpleNamespace(layer_types=["full_attention"], num_hidden_layers=1))
        config = load_config()
        config["lora"]["full_attention"] = ["q_proj"]
        self.assertEqual(attention_targets(model, config), [f"{DECODER}.0.self_attn.q_proj"])
        adapter = SimpleNamespace(base_model_name_or_path=MODEL_ID, revision=config["model_revision"],
                                  r=32, lora_alpha=64, target_modules={"q_proj"})
        with patch("peft.PeftConfig.from_pretrained", return_value=adapter):
            with self.assertRaisesRegex(ValueError, "provenance or text targets"):
                load_adapter(model, config, Path("unused"))
