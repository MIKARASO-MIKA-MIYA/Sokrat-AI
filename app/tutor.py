from __future__ import annotations

import csv
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import leaks_answer, names_asymptotic_answer, names_small_integer
from app.quantities import inconsistent_conversion
from app.retrieval import ExampleIndex
from training.quality import (CONFIRMATION, FIELDS, TARGET_FIELDS, folded, has_bad_unicode, has_language,
                              leak_reasons, same_answer, target_errors)

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").rstrip("\n")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
LOGGER = logging.getLogger(__name__)
HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string", "minLength": 1},
        "hint_steps": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 2,
            "maxItems": 4,
        },
        "check_question": {"type": "string", "minLength": 1},
    },
    "required": list(TARGET_FIELDS),
    "additionalProperties": False,
}
FALLBACK = {
    "ru": {
        "correct": "Ответ верный. Его можно обосновать проверкой по исходному условию.",
        "incorrect": "Ответ расходится с условием. Проверь, на каком шаге впервые получилось расхождение.",
        "math": ("Подставь свой результат в исходное условие.", "Проверь каждое преобразование обратным действием.",
                 "Выполняются ли все условия после подстановки?"),
        "physics": ("Запиши известные величины в согласованных единицах.", "Проверь, связывает ли выбранный закон эти величины.",
                    "Какая размерность должна быть у искомой величины?"),
        "chemistry": ("Выпиши вещества и величины, указанные в условии.", "Сверь вычисление с законами сохранения, которые применимы к задаче.",
                      "Какая проверка по условию покажет, что соотношение выбрано верно?"),
        "informatics": ("Выпиши начальное состояние алгоритма.", "Проследи изменение состояния после каждой операции.",
                        "На каком шаге можно проверить своё предположение?"),
    },
    "kk": {
        "correct": "Жауабың дұрыс. Оны бастапқы шарт бойынша тексеріп, негіздеуге болады.",
        "incorrect": "Жауап шартқа сәйкес келмейді. Айырмашылық алғаш қай қадамда шыққанын тексер.",
        "math": ("Өз нәтижеңді бастапқы шартқа қой.", "Әр түрлендіруді кері амалмен тексер.",
                 "Орнына қойғаннан кейін барлық шарт орындала ма?"),
        "physics": ("Белгілі шамаларды бірдей өлшемдер жүйесінде жаз.", "Таңдаған заң осы шамаларды байланыстыра ма, тексер.",
                    "Ізделетін шаманың өлшем бірлігі қандай болуы керек?"),
        "chemistry": ("Шартта берілген заттар мен шамаларды жаз.", "Есептеуді осы жағдайға қолданылатын сақталу заңдарымен тексер.",
                      "Қатынастың дұрыс таңдалғанын шарт бойынша қалай тексересің?"),
        "informatics": ("Алгоритмнің бастапқы күйін жаз.", "Әр әрекеттен кейін күйдің қалай өзгеретінін бақыла.",
                        "Қай қадамда өз болжамыңды тексере аласың?"),
    },
}


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    picked, seen = [], set()
    for row in rows:
        target = parse_answer(reference_json(row))
        if row["language"] not in seen and target is not None and response_is_safe(target, row):
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict) -> str:
    return json.dumps({field: row[field] for field in FIELDS}, ensure_ascii=False, separators=(",", ":"))


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


def unique_object(pairs: list[tuple]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return values


def parse_answer(raw: str) -> TutorAnswer | None:
    try:
        data = json.loads(raw, object_pairs_hook=unique_object)
    except (TypeError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data) != set(TARGET_FIELDS):
        return None
    hints = data["hint_steps"]
    if not isinstance(hints, list) or not 2 <= len(hints) <= 4:
        return None
    fields = [data["diagnosis"], *hints, data["check_question"]]
    if any(not isinstance(field, str) or not field.strip() for field in fields):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [hint.strip() for hint in hints], data["check_question"].strip())


def response_leaks(answer: TutorAnswer, row: dict) -> bool:
    correct, task = row["correct_answer"], row["task"]
    text = answer.text()
    return bool(leak_reasons(answer.to_dict(), correct, task) or leaks_answer(text, correct, task)
                or names_small_integer(text, correct) or names_asymptotic_answer(text, correct))


def has_unexpected_han(text: str, task: str) -> bool:
    return bool(set(HAN.findall(text)) - set(HAN.findall(task)))


def response_is_safe(answer: TutorAnswer, row: dict, *, check_units: bool = False) -> bool:
    return (not target_errors(answer.to_dict(), row["language"])
            and not has_unexpected_han(answer.text(), row["task"])
            and not response_leaks(answer, row)
            and not (check_units and any(inconsistent_conversion(field)
                                        for field in [answer.diagnosis, *answer.hint_steps, answer.check_question])))


def safe_fragment(text: str, row: dict) -> bool:
    return (has_language(text, row["language"]) and not has_bad_unicode(text)
            and not has_unexpected_han(text, row["task"])
            and not any(token in text for token in ("<|", "<think>", "</think>"))
            and not response_leaks(TutorAnswer(text), row))


def replace_unexpected_han(answer: TutorAnswer, fallback: TutorAnswer, task: str) -> TutorAnswer:
    diagnosis = fallback.diagnosis if has_unexpected_han(answer.diagnosis, task) else answer.diagnosis
    question = (fallback.check_question if has_unexpected_han(answer.check_question, task)
                else answer.check_question)
    hints = [hint for hint in answer.hint_steps if not has_unexpected_han(hint, task)]
    for hint in fallback.hint_steps:
        if len(hints) >= 2:
            break
        if folded(hint) not in {folded(existing) for existing in hints}:
            hints.append(hint)
    return TutorAnswer(diagnosis, hints, question)


def keep_safe_fields(answer: TutorAnswer, fallback: TutorAnswer, row: dict, *, check_units: bool = False) -> TutorAnswer:
    def safe(text):
        return safe_fragment(text, row) and not (check_units and inconsistent_conversion(text))

    diagnosis = answer.diagnosis if safe(answer.diagnosis) else fallback.diagnosis
    question = (answer.check_question if "?" in answer.check_question and safe(answer.check_question)
                else fallback.check_question)
    hints = {}
    for hint in [*answer.hint_steps, *fallback.hint_steps]:
        if len(hint.split()) >= 2 and safe(hint):
            hints.setdefault(folded(hint), hint)
        if len(hints) >= max(2, len(answer.hint_steps)):
            break
    return TutorAnswer(diagnosis, list(hints.values()), question)


class GenerationError(Exception):
    pass


class RuleBackend:
    def answer(self, row: dict) -> TutorAnswer:
        messages = FALLBACK[row["language"]]
        outcome = "correct" if same_answer(row["student_answer"], row["correct_answer"]) else "incorrect"
        first, second, question = messages[row["subject"]]
        return TutorAnswer(messages[outcome], [first, second], question)

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        return json.dumps(self.answer(row).to_dict(), ensure_ascii=False)


class HFBackend:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081").rstrip("/")
        self.examples = ExampleIndex(strict_context=os.getenv("TUTOR_STAGE08_GUARDS") == "1")
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def is_ready(self) -> bool:
        try:
            with self.requests.Session() as client:
                client.trust_env = False
                response = client.get(f"{self.url}/health", timeout=1)
                return response.ok and response.json().get("status") == "ok"
        except (self.requests.RequestException, ValueError, AttributeError):
            return False

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        messages = build_messages(row, fewshot)
        if not fewshot:
            messages[-1:-1] = self.examples.find(row)
        try:
            with self.requests.Session() as client:
                client.trust_env = False
                response = client.post(f"{self.url}/v1/chat/completions", timeout=(1, 24), json={
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {"type": "json_object", "schema": RESPONSE_SCHEMA},
                })
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
        except (self.requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            raise GenerationError(type(exc).__name__) from exc
        if not isinstance(content, str):
            raise GenerationError("Missing generation content")
        return content


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        self.check_units = os.getenv("TUTOR_STAGE08_GUARDS") == "1"
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)

    def is_ready(self) -> bool:
        return not isinstance(self.backend, LlamaCppBackend) or self.backend.is_ready()

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        try:
            raw = self.backend.generate(row, self.fewshot)
        except GenerationError as exc:
            LOGGER.warning("Tutor generation failed: %s", exc)
            raw = ""
        parsed = parse_answer(raw)
        fallback = RuleBackend().answer(row)
        if parsed is not None:
            prefix = folded(CONFIRMATION[row["language"]])
            correct = same_answer(row["student_answer"], row["correct_answer"])
            if folded(parsed.diagnosis).startswith(prefix) != correct:
                parsed = TutorAnswer(fallback.diagnosis, parsed.hint_steps, parsed.check_question)
            if has_unexpected_han(parsed.text(), row["task"]):
                parsed = replace_unexpected_han(parsed, fallback, row["task"])
            if response_is_safe(parsed, row, check_units=self.check_units):
                return parsed, raw
        if parsed is not None and has_language(parsed.text(), row["language"]):
            repaired = keep_safe_fields(parsed, fallback, row, check_units=self.check_units)
            if response_is_safe(repaired, row, check_units=self.check_units):
                return repaired, raw
        if response_is_safe(fallback, row, check_units=self.check_units):
            return fallback, raw
        return None, raw
