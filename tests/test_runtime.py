import json
import unittest
from unittest.mock import Mock, patch

import requests
from pydantic import ValidationError

from app.leak import names_small_integer
from app.server import TutorRequest, health
from app.tutor import GenerationError, LlamaCppBackend, Tutor, build_messages, parse_answer
from training.settings import load_config


REQUEST = {
    "subject": "math",
    "language": "ru",
    "task": "Вычисли сумму данных чисел.",
    "correct_answer": "12",
    "student_answer": "13",
}

SAFE = {
    "diagnosis": "Возможно, при переносе слагаемого потерялся знак.",
    "hint_steps": ["Сравни знаки в исходной записи.", "Проверь выражение обратным преобразованием."],
    "check_question": "Что изменилось после обратного преобразования?",
}


class ParserTests(unittest.TestCase):
    def test_rejects_invalid_shapes_without_coercion(self):
        for fields in (
            dict(SAFE, check_question=None),
            dict(SAFE, hint_steps=["Один шаг"]),
            dict(SAFE, hint_steps=["Шаг"] * 5),
            dict(SAFE, hint_steps=["Проверь условие", 42]),
            dict(SAFE, check_question="  "),
            dict(SAFE, extra="лишнее поле"),
        ):
            with self.subTest(fields=fields):
                self.assertIsNone(parse_answer(json.dumps(fields)))
        self.assertIsNone(parse_answer('{"diagnosis":"первый",'+json.dumps(SAFE)[1:]))
        self.assertIsNone(parse_answer(json.dumps(SAFE) * 2))
        self.assertEqual(parse_answer(json.dumps(SAFE)).to_dict(), SAFE)

    def test_inference_prompt_matches_supervised_format(self):
        messages = build_messages(dict(REQUEST, id=7), [])
        self.assertEqual(messages[0]["content"], load_config()["system_prompt"])
        self.assertEqual(messages[1]["content"], json.dumps(REQUEST, ensure_ascii=False, separators=(",", ":")))
        self.assertNotIn("id", json.loads(messages[1]["content"]))


class TutorTests(unittest.TestCase):
    def test_valid_model_answer_passes_through(self):
        tutor = Tutor("rule")
        with patch.object(tutor.backend, "generate", return_value=json.dumps(SAFE)):
            result, _ = tutor.answer(REQUEST)
        self.assertEqual(result.to_dict(), SAFE)

    def test_replaces_unsafe_or_incomplete_generation(self):
        tutor = Tutor("rule")
        for row, generated in (
            (REQUEST, dict(SAFE, diagnosis="Ответ двенадцать.")),
            (dict(REQUEST, task="Проверь сумму, в записи которой уже встречается 12."),
             dict(SAFE, diagnosis="Ответ 12.")),
            (dict(REQUEST, student_answer="12"), dict(SAFE, diagnosis="Ответ 12 верен.")),
            (REQUEST, dict(SAFE, hint_steps=["Проверь формулу:\ffrac"] * 2)),
            (REQUEST, dict(SAFE, check_question="Проверь результат.")),
            (dict(REQUEST, language="kk"), SAFE),
        ):
            with self.subTest(row=row, generated=generated):
                with patch.object(tutor.backend, "generate", return_value=json.dumps(generated)):
                    result, _ = tutor.answer(row)
                self.assertIsNotNone(result)
                self.assertNotEqual(result.to_dict(), generated)
                self.assertNotIn("12", result.text())
                self.assertEqual(len(result.hint_steps), 2)
                self.assertTrue(result.check_question.endswith("?"))
        correct, _ = tutor.answer(dict(REQUEST, student_answer="12"))
        self.assertTrue(correct.diagnosis.startswith("Ответ верный."))

    def test_keeps_safe_fields_when_another_field_discloses_the_answer(self):
        tutor = Tutor("rule")
        generated = dict(SAFE, hint_steps=[SAFE["hint_steps"][0], "Результат равен 12."])
        with patch.object(tutor.backend, "generate", return_value=json.dumps(generated)):
            result, _ = tutor.answer(REQUEST)
        self.assertEqual(result.diagnosis, SAFE["diagnosis"])
        self.assertEqual(result.hint_steps[0], SAFE["hint_steps"][0])
        self.assertEqual(result.check_question, SAFE["check_question"])
        self.assertEqual(len(result.hint_steps), 2)
        self.assertNotIn("12", result.text())

    def test_repairs_unexpected_han_only_in_affected_field(self):
        tutor = Tutor("rule")
        generated = dict(SAFE, hint_steps=[SAFE["hint_steps"][0], "1 л = 10⁻³ м³"],
                         check_question="Что изменится, если знак 保持不变?")
        with patch.object(tutor.backend, "generate", return_value=json.dumps(generated)):
            result, _ = tutor.answer(REQUEST)
        self.assertEqual(result.diagnosis, SAFE["diagnosis"])
        self.assertEqual(result.hint_steps, generated["hint_steps"])
        self.assertNotEqual(result.check_question, generated["check_question"])

    def test_retains_han_names_already_in_task(self):
        tutor = Tutor("rule")
        row = dict(REQUEST, task="Проверь сумму жителей пунктов 北京 и Алматы.")
        generated = dict(SAFE, check_question="Какие слагаемые относятся к пункту 北京?")
        with patch.object(tutor.backend, "generate", return_value=json.dumps(generated)):
            result, _ = tutor.answer(row)
        self.assertEqual(result.to_dict(), generated)

    def test_correct_student_is_confirmed_even_if_model_claims_an_error(self):
        tutor = Tutor("rule")
        row = dict(REQUEST, student_answer="12")
        with patch.object(tutor.backend, "generate", return_value=json.dumps(SAFE)):
            result, _ = tutor.answer(row)
        self.assertTrue(result.diagnosis.startswith("Ответ верный."))
        self.assertEqual(result.hint_steps, SAFE["hint_steps"])
        self.assertNotIn("12", result.text())

    def test_guard_repairs_only_field_with_equivalent_complexity(self):
        tutor = Tutor("rule")
        row = dict(REQUEST, subject="informatics", correct_answer="O(n^3)", student_answer="O(n^2)")
        generated = dict(SAFE, check_question="Искомая сложность — O(k³)?")
        with patch.object(tutor.backend, "generate", return_value=json.dumps(generated)):
            result, _ = tutor.answer(row)
        self.assertIsNotNone(result)
        self.assertNotIn("O(k³)", result.text())
        self.assertEqual(result.diagnosis, SAFE["diagnosis"])
        self.assertEqual(result.hint_steps, SAFE["hint_steps"])

    def test_generation_error_returns_fallback(self):
        tutor = Tutor("rule")
        with patch.object(tutor.backend, "generate", side_effect=GenerationError("timeout")):
            with self.assertLogs("app.tutor", "WARNING"):
                result, raw = tutor.answer(REQUEST)
        self.assertEqual(raw, "")
        self.assertEqual(len(result.hint_steps), 2)

    def test_guard_recognizes_ru_and_kk_small_integer_results(self):
        self.assertTrue(names_small_integer("Ответ двенадцать.", "12"))
        self.assertTrue(names_small_integer("Нәтиже — он екі.", "12"))
        self.assertFalse(names_small_integer("Проверь двенадцать вариантов.", "12"))
        self.assertFalse(names_small_integer("Нәтиже — он екі.", "2"))

    def test_validates_input_and_propagates_readiness(self):
        for field in ({"language": "en"}, {"subject": "history"}, {"task": "   "}, {"task": "x" * 8193}):
            with self.assertRaises(ValidationError):
                TutorRequest.model_validate(dict(REQUEST, **field))
        self.assertEqual(TutorRequest.model_validate(REQUEST).language, "ru")
        with patch("app.server.tutor.is_ready", return_value=False):
            from fastapi import HTTPException

            with self.assertRaises(HTTPException) as error:
                health()
            self.assertEqual(error.exception.status_code, 503)


class LlamaBackendTests(unittest.TestCase):
    def test_generation_requests_schema_and_bounds_timeout(self):
        backend = LlamaCppBackend()
        with patch("requests.Session") as session:
            client = session.return_value.__enter__.return_value
            client.post.return_value.json.return_value = {"choices": [{"message": {"content": json.dumps(SAFE)}}]}
            self.assertEqual(json.loads(backend.generate(REQUEST, [])), SAFE)
        args, kwargs = client.post.call_args
        self.assertTrue(args[0].endswith("/v1/chat/completions"))
        self.assertFalse(client.trust_env)
        self.assertEqual(kwargs["timeout"], (1, 24))
        self.assertFalse(kwargs["json"]["chat_template_kwargs"]["enable_thinking"])
        schema = kwargs["json"]["response_format"]["schema"]
        self.assertEqual(set(schema["required"]), set(SAFE))
        self.assertFalse(schema["additionalProperties"])

    def test_upstream_timeout_and_unavailable_health(self):
        backend = LlamaCppBackend()
        with patch("requests.Session") as session:
            client = session.return_value.__enter__.return_value
            client.post.side_effect = requests.Timeout()
            client.get.side_effect = requests.Timeout()
            with self.assertRaises(GenerationError):
                backend.generate(REQUEST, [])
            self.assertFalse(backend.is_ready())
            client.get.side_effect = None
            client.get.return_value = Mock(ok=True)
            client.get.return_value.json.return_value = {"status": "ok"}
            self.assertTrue(backend.is_ready())
