import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from app.quantities import inconsistent_conversion
from app.retrieval import formulas, suitable_target
from app.tutor import TutorAnswer, keep_safe_fields
from training.prepare import ROOT
from training.settings import load_config
from training.stage08_data import PLAN, curriculum, prepare
from training.stage08_eval import load_holdout, verify_independence
from training.stage08_train import config_for_experiment, experiments_data, parent_report


class Stage08DataTests(unittest.TestCase):
    def test_pinned_partitions_labels_and_independence(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "prepared"
            prepare(destination)
            rows, info = experiments_data(load_config(), destination)
            self.assertEqual([len(rows[name]) for name in ("train", "validation", "anchor")], [1666, 353, 353])
            self.assertEqual(info["anchor"]["sha256"], load_config()["prepared_splits"]["validation"]["sha256"])
            audit = json.loads((destination / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(len(audit["synthesized"]), 8)
            self.assertEqual(set(audit["synthesized"].values()), {4})
            self.assertFalse(audit["omissions"])
            edits = Counter(edit["rule"] for edit in audit["corrections"] if edit["split"] == "validation")
            self.assertEqual(edits, {"hcl_wrong_acid": 10})
            holdout = load_holdout(ROOT / "docs/reports/stage-08/holdout.json", plan["holdout_sha256"])
            self.assertEqual(verify_independence(holdout, [destination / "train.jsonl"]), 3697)

    def test_curriculum_orders_bands_and_interleaves_subjects(self):
        records = [(i, {"subject": subject, "language": language}, band, "miss")
                   for i, (subject, language, band) in enumerate([
                       ("math", "ru", (1, 0)), ("math", "ru", (0, 0)), ("math", "ru", (0, 0)),
                       ("physics", "kk", (0, 0)), ("math", "kk", (1, 1)),
                   ])]
        order = curriculum(records, 42)
        self.assertEqual(set(order), set(range(5)))
        self.assertEqual(order[-2:], [0, 4])
        self.assertEqual(order[1], 3)
        self.assertEqual(order, curriculum(records, 42))


class Stage08TrainingTests(unittest.TestCase):
    def test_parent_state_is_never_accepted_by_filename_only(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            (parent / "adapter_model.safetensors").write_bytes(b"diagnostic fixture")
            (parent / "optimizer.pt").write_bytes(b"must not be read")
            with self.assertRaisesRegex(ValueError, "checkpoint-103"):
                parent_report(parent, plan, cpu_smoke=False)
            smoke = parent_report(parent, plan, cpu_smoke=True)
            self.assertEqual(smoke["optimizer_load"], "fresh")
            self.assertTrue(smoke["state_files"]["optimizer.pt"])

    def test_experiments_and_notebook_are_reproducible_without_embedded_results(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        config = load_config()
        for name in plan["experiments"]:
            options = config_for_experiment(config, plan, name)["training"]
            self.assertIn(options["epochs"], (1, 2, 3))
            self.assertEqual(options["effective_batch_size"], 16)
            self.assertEqual(options["max_grad_norm"], 1.0)
        notebook = json.loads((ROOT / "kaggle/stage08.ipynb").read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), f"kaggle/stage08.ipynb:{index}", "exec")


class Stage08RuntimeTests(unittest.TestCase):
    def test_detects_unambiguous_conversions_only(self):
        for text in ("2 кг = 200 г", "1 ч = 60 с", "1,5 м = 0,15 см", "2 м = 2 с"):
            with self.subTest(text=text):
                self.assertTrue(inconsistent_conversion(text))
        for text in ("0,25 л = 250 мл", "2 мин = 120 с", "2 × 5 м = 10 м", "6 м = 2 м + 4 м",
                     "0,004 Моль = 4 ммоль", "0 °C = 273 K", "1 MiB = 8388608 бит"):
            with self.subTest(text=text):
                self.assertFalse(inconsistent_conversion(text))

    def test_context_normalizes_formulas_and_filters_answered_checks(self):
        self.assertEqual(formulas("H₂SO₄ и HCl"), formulas("HCl плюс H2SO4"))
        self.assertTrue(formulas("NaCl").isdisjoint(formulas("KCl")))
        row = {"task": "Сравни результаты вычислений.", "language": "ru", "correct_answer": "879"}
        target = {"diagnosis": "Проверь расчёт.", "hint_steps": ["Выпиши единицы", "Проверь множитель"],
                  "check_question": "Чем отличаются величины? Вот готовое объяснение."}
        self.assertTrue(suitable_target(row, target))
        self.assertFalse(suitable_target(row, target, strict_context=True))

    def test_conversion_repair_preserves_safe_fields(self):
        original = TutorAnswer("Проверь переход между единицами.", ["Сначала выпиши исходные данные", "Два килограмма это 2 кг = 20 г"],
                               "Как проверить масштаб без вычисления ответа?")
        fallback = TutorAnswer("Сверь единицы.", ["Запиши исходное соотношение", "Проверь причину различия"],
                               "Что означает приставка?")
        row = {"task": "Сравни величины.", "language": "ru", "correct_answer": "879"}
        repaired = keep_safe_fields(original, fallback, row, check_units=True)
        self.assertEqual(repaired.diagnosis, original.diagnosis)
        self.assertEqual(repaired.check_question, original.check_question)
        self.assertIn(original.hint_steps[0], repaired.hint_steps)
        self.assertNotIn(original.hint_steps[1], repaired.hint_steps)


if __name__ == "__main__":
    unittest.main()
