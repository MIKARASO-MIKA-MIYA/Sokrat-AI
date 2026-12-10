import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.retrieval import ExampleIndex
from app.tutor import LlamaCppBackend, build_messages

CASE = {
    "subject": "informatics",
    "language": "kk",
    "task": "−11 санын 8 биттік қосымша кодта жазыңыз.",
    "correct_answer": "11110101",
    "student_answer": "11110100",
}

def record(row: dict, diagnosis: str) -> str:
    messages = build_messages(row, [])
    messages.append({"role": "assistant", "content": json.dumps({
        "diagnosis": diagnosis,
        "hint_steps": ["Модульді берілген разрядтармен жаз.", "Биттерді терістеп, бірді қос."],
        "check_question": "Кері кодтан қосымша код қалай алынады?",
    }, ensure_ascii=False)})
    return json.dumps({"messages": messages}, ensure_ascii=False)

class ExampleIndexTests(unittest.TestCase):
    def test_match_is_same_language_subject_and_status_with_distinct_task(self):
        records = [
            record(CASE, "same task"),
            record(dict(CASE, task="−12 санын 8 биттік қосымша кодта жазыңыз.", language="ru"), "different language"),
            record(dict(CASE, task="−13 санын 8 биттік қосымша кодта жазыңыз.", subject="math"), "different subject"),
            record(dict(CASE, task="−14 санын 8 биттік қосымша кодта жазыңыз.", student_answer="4", correct_answer="4"), "correct"),
            record(dict(CASE, task="−15 санын 8 биттік қосымша кодта жазыңыз."), "matched"),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text("\n".join(records), encoding="utf-8")
            messages = ExampleIndex(path).find(CASE)
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(json.loads(messages[1]["content"])["diagnosis"], "matched")

    def test_low_relevance_preserves_original_prompt(self):
        index = ExampleIndex()
        row = {"language": "kk", "subject": "math", "task": "Теңдеуді шеш: 4(2x − 3) = 5x + 9.",
               "correct_answer": "7", "student_answer": "4"}
        self.assertEqual(index.find(row), ())
        backend = LlamaCppBackend()
        self.assertTrue(backend.examples.find(CASE))

    def test_missing_examples_allow_zero_shot(self):
        with TemporaryDirectory() as directory:
            index = ExampleIndex(Path(directory) / "missing.jsonl")
        self.assertEqual(index.find(CASE), ())
