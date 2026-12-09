import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from training.feedback import loop_hints, raster_question
from training.prepare import CONFIG, OUTPUT, ROOT, build, duplicates, load_source, topic_groups
from training.quality import HYPOTHESIS, has_bad_unicode, has_language, leak_reasons, split_hints, target_errors
from training.sft import IGNORE_INDEX, NON_THINKING_HEADER, TURN_END, encode_for_sft, pad_features
from training.source_checks import source_reasons
from training.validate import read_jsonl, validate_example, verify_artifacts, verify_no_overlap


def target(diagnosis="Возможно, нужно пересчитать.", hints=None, question="Как перепроверить вычисление?"):
    return {"diagnosis": diagnosis, "hint_steps": hints or ["Запиши правило.", "Выполни проверку."], "check_question": question}


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.train, cls.validation, cls.summary = verify_artifacts(OUTPUT)
        cls.raw, _ = load_source(cls.config)

    def test_original_files_match_audit_01(self):
        self.assertEqual(len(self.raw), 2000)
        expected = {
            "train.csv": self.config["source_sha256"],
            "check.csv": "5ecefcbeddee0d0d1c3fe2a996ffec95b9861f2573033dd0220ccaf5c33270ba",
        }
        for filename, digest in expected.items():
            self.assertEqual(hashlib.sha256((ROOT / "data" / filename).read_bytes()).hexdigest(), digest)

    def test_all_examples_validate_with_exact_keys(self):
        inputs = [validate_example(example, self.config) for example in self.train + self.validation]
        self.assertEqual(len(inputs) + self.summary["excluded"], 2000)
        self.assertIn("\n    ", next(user["task"] for user in inputs if "count += 1" in user["task"]))
        for user in inputs:
            self.assertEqual(set(user), {"subject", "language", "task", "student_answer", "correct_answer"})

    def test_reference_formulas_and_kazakh_text_are_preserved(self):
        original = {(row["subject"], row["language"], row["task"]): row for row in self.raw}
        seen, distinctive = set(), set()
        for example in self.train + self.validation:
            user = json.loads(example["messages"][1]["content"])
            response = json.loads(example["messages"][2]["content"])
            row = original[user["subject"], user["language"], user["task"]]
            if row["topic"] == "подсчёт числа операций в циклах" and row["is_correct"] == "true":
                self.assertEqual(response["hint_steps"], loop_hints(row["task"], row["language"]))
            else:
                self.assertEqual(response["hint_steps"], split_hints(row["ref_hints"]))
            combined = " ".join([response["diagnosis"], *response["hint_steps"], response["check_question"]])
            self.assertTrue(has_language(combined, user["language"]))
            self.assertFalse(has_bad_unicode(combined))
            if user["language"] == "kk":
                distinctive.update(set(combined.casefold()) & set("әғқңөұүһі"))
            if any("|" in hint for hint in response["hint_steps"]):
                seen.add(row["topic"])
        self.assertTrue(set("әғқңөұүі") <= distinctive)
        self.assertEqual(seen, {"закон Гесса", "модуль степени комплексного числа"})

    def test_no_topic_or_numeric_template_overlap(self):
        train, validation = ([json.loads(example["messages"][1]["content"]) for example in split]
                             for split in (self.train, self.validation))
        verify_no_overlap(train, validation)
        for name in ("train", "validation"):
            self.assertEqual(len(self.summary["splits"][name]["subject_language"]), 8)
        self.assertFalse(set(self.summary["splits"]["train"]["topic"]) & set(self.summary["splits"]["validation"]["topic"]))

    def test_generation_is_deterministic(self):
        _, train, validation, review, summary = build()
        self.assertEqual([example for _, example in train], self.train)
        self.assertEqual([example for _, example in validation], self.validation)
        self.assertEqual(review, read_jsonl(OUTPUT / "review.jsonl"))
        self.assertEqual(summary, self.summary)

    def test_quarantines_an_ambiguous_chemistry_condition(self):
        row = next(item for item in self.raw if item["id"] == "45")
        self.assertIn("unspecified_copper_oxidation_state", source_reasons(row))
        review = {item["id"]: item["reasons"] for item in read_jsonl(OUTPUT / "review.jsonl")}
        self.assertIn("unspecified_copper_oxidation_state", review["45"])

    def test_duplicate_conflicting_answer_is_detected(self):
        first = self.raw[0]
        second = dict(first, id="4001", correct_answer="99999")
        result = duplicates([first, second])
        self.assertIn("conflicting_task_answers", result[first["id"]])
        self.assertIn("conflicting_task_answers", result[second["id"]])

    def test_schema_rejects_extra_input_fields_and_empty_target(self):
        entry = copy.deepcopy(self.train[0])
        user = json.loads(entry["messages"][1]["content"])
        user["id"] = "100"
        entry["messages"][1]["content"] = json.dumps(user)
        with self.assertRaisesRegex(ValueError, "input fields"):
            validate_example(entry, self.config)
        self.assertIn("empty_target_field", target_errors(target(question=""), "ru"))
        self.assertIn("wrong_hint_count", target_errors(target(hints=["Единственная подсказка."]), "ru"))

    def test_non_evidenced_method_claim_rejected(self):
        example = next(item for item in self.train if json.loads(item["messages"][2]["content"])["diagnosis"].startswith(HYPOTHESIS["ru"]))
        altered = copy.deepcopy(example)
        response = json.loads(altered["messages"][2]["content"])
        response["diagnosis"] = "Ты решил уравнение неверным способом."
        altered["messages"][2]["content"] = json.dumps(response)
        with self.assertRaisesRegex(ValueError, "explicitly tentative"):
            validate_example(altered, self.config)

    def test_jsonl_rejects_duplicate_keys_and_blank_rows(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "bad.jsonl"
            for content in ('{"messages":[],"messages":[]}\n', '\n', '{"messages":[]}\r\n'):
                with self.subTest(content=content):
                    path.write_bytes(content.encode("utf-8"))
                    with self.assertRaises(ValueError):
                        read_jsonl(path)


class QualityTests(unittest.TestCase):
    def test_pipe_within_math_is_literal(self):
        raw = "Запиши |a + bi|. | Сохрани |zⁿ| = |z|ⁿ. | Найди |ΔH|."
        self.assertEqual(split_hints(raw), ["Запиши |a + bi|.", "Сохрани |zⁿ| = |z|ⁿ.", "Найди |ΔH|."])

    def test_direct_and_indirect_leaks(self):
        for text, answer, task, tag in (
            ("Используй 7/12.", "7/12", "Сложи дроби.", "literal_or_equivalent_answer"),
            ("Результат: 1/2.", "0,5", "Найди долю.", "literal_or_equivalent_answer"),
            ("Результат: 3.", "3", "x уже равен 3.", "answer_also_in_task"),
            ("Ответ: 9 + 4.", "13", "Каково значение?", "computed_equivalent_answer"),
            ("Дұрыс жауап: төрт.", "4", "Мәнін табыңыз.", "answer_in_words"),
            ("Итого -1 < x < 3.", "(−1; 3)", "Реши неравенство.", "equivalent_interval_answer"),
        ):
            with self.subTest(tag=tag):
                self.assertIn(tag, leak_reasons(target(text), answer, task))
        self.assertEqual(leak_reasons(target("Правило Байеса определяет условную вероятность."), "19,1", "Условие"), [])

    def test_grouping_keeps_near_variants_and_translations_together(self):
        rows = [dict(topic="одна тема", task="Найди S для 17"), dict(topic="одна тема", task="S мәнін табыңыз"),
                dict(topic="другая тема", task="Найди S для 42")]
        self.assertEqual(len(topic_groups([(row, {}) for row in rows])), 1)
        with self.assertRaisesRegex(ValueError, "template crosses"):
            verify_no_overlap([rows[0]], [rows[2]])

    def test_language_marker_and_unicode(self):
        self.assertTrue(has_language("Қалған мәнді қойып, теңдікті тексер.", "kk"))
        self.assertTrue(has_language("Сверь условие и запиши выражение.", "ru"))
        self.assertFalse(has_language("Подставь число.", "kk"))
        self.assertTrue(has_bad_unicode("Формула \ufffd"))
        self.assertFalse(has_bad_unicode("|zⁿ| = |z|ⁿ; H₂SO₄; қ; ∫₀¹; −π"))

    def test_repaired_loop_formula_and_palette_question(self):
        hints = loop_hints("i = 1\nwhile i < n:\n    i *= 2", "ru")
        self.assertIn("⌈log₂ n⌉", hints[1])
        question = "Каким станет объём, если число цветов уменьшить до 16?"
        self.assertNotEqual(raster_question("Картинка использует палитру из 4 цветов.", question, "ru"), question)
        self.assertEqual(raster_question("Картинка использует палитру из 64 цветов.", question, "ru"), question)


class FakeTokenizer:
    eos_token = TURN_END
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and enable_thinking is False
        prefix = "SYS+USR" + NON_THINKING_HEADER
        return prefix if add_generation_prompt else prefix + messages[-1]["content"] + TURN_END + "\n"

    def encode(self, value, *, add_special_tokens):
        assert add_special_tokens is False
        return list(map(ord, value))


class LossTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.tokenizer = FakeTokenizer()
        self.example = {"messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "user"},
                                     {"role": "assistant", "content": '{"diagnosis":"Контроль."}'}]}

    def test_supervises_only_assistant_json_and_end_of_turn(self):
        result = encode_for_sft(self.example, self.tokenizer, self.config)
        offset = len("SYS+USR" + NON_THINKING_HEADER)
        self.assertEqual(result["labels"][:offset], [IGNORE_INDEX] * offset)
        self.assertEqual(result["labels"][offset:], list(map(ord, self.example["messages"][2]["content"] + TURN_END)))

    def test_padding_and_rejecting_truncation(self):
        full = encode_for_sft(self.example, self.tokenizer, self.config)
        shorter = {key: value[:-1] for key, value in full.items()}
        batch = pad_features([full, shorter], 0)
        self.assertEqual((batch["input_ids"][1][-1], batch["attention_mask"][1][-1], batch["labels"][1][-1]), (0, 0, IGNORE_INDEX))
        with self.assertRaisesRegex(ValueError, "refusing to truncate"):
            encode_for_sft(self.example, self.tokenizer, dict(self.config, max_length=1))
