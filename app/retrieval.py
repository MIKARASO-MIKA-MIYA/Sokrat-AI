import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from training.quality import leak_reasons, same_answer, target_errors, task_key

DEFAULT_EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "prepared" / "train.jsonl"
MIN_SCORE = 0.50
MIN_EXAMPLE_COVERAGE = 0.40
TERMS = re.compile(r"[^\W\d_]{2,}|[+→⇌∫−*/=]")
OPERATIONS = re.compile(r"\b(?:log[₀-₉0-9]*|ln|sin|cos|tan|sqrt|range|push|pop|xor|and|or)\b|[√∫⇌]", re.I)
UNIT = re.compile(
    r"\d[ \u00a0]*(°\s*[cсfф]|°|мкф|мкf|кг|см³|м³|см²|м²|моль/л|моль|кпа|па|кдж|дж|"
    r"квт|вт|мл|л|км/ч|км/сағ|м/с|км|см|мм|м|г|к|k|с|s|мин|сағ|ч|к?ом|в|а|байт|бит)(?![\w/³²])",
    re.I,
)
UNIT_FAMILIES = (
    {"°c", "°с", "°f", "°ф", "k", "к"}, {"кг", "г"}, {"см³", "м³", "мл", "л"},
    {"кпа", "па"}, {"кдж", "дж"}, {"квт", "вт"}, {"км/ч", "км/сағ", "м/с"},
    {"км", "м", "см", "мм"}, {"с", "s", "мин", "сағ", "ч"}, {"бит", "байт"},
    {"ом", "ком"},
)
ALIASES = {"°с": "°c", "°ф": "°f", "к": "k", "s": "с", "км/сағ": "км/ч", "сағ": "ч", "мкf": "мкф"}


def scope(task: str) -> tuple[frozenset[str], frozenset[str]]:
    operations = frozenset(re.sub(r"[₀-₉0-9]+$", "", word.casefold()) for word in OPERATIONS.findall(task))
    units = (unit.casefold().replace(" ", "") for unit in UNIT.findall(task) if unit != "к")
    return operations, frozenset(ALIASES.get(unit, unit) for unit in units)


def compatible(query: tuple, example: tuple) -> bool:
    if query[0] != example[0]:
        return False
    for family in UNIT_FAMILIES:
        left, right = query[1] & family, example[1] & family
        if left and right and left.isdisjoint(right):
            return False
    return True


def suitable_target(row: dict, target: dict) -> bool:
    if target_errors(target, row["language"]) or leak_reasons(target, row["correct_answer"], row["task"]):
        return False
    question = task_key(target["check_question"]).rstrip("? .")
    return not (len(question.split()) >= 5 and question in task_key(row["task"]))


@dataclass(frozen=True)
class Example:
    key: str
    terms: set[str]
    correct: bool
    scope: tuple[frozenset[str], frozenset[str]]
    messages: tuple[dict, dict]


class ExampleIndex:
    def __init__(self, path: Path = DEFAULT_EXAMPLES):
        self.groups = {}
        self.frequency = Counter()
        self.excluded = 0
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    _, user, assistant = json.loads(line)["messages"]
                    row = json.loads(user["content"])
                    target = json.loads(assistant["content"])
                    if not suitable_target(row, target):
                        self.excluded += 1
                        continue
                    group = row["subject"], row["language"]
                    terms = set(TERMS.findall(row["task"].casefold()))
                    correct = same_answer(row["correct_answer"], row["student_answer"])
                    example = Example(task_key(row["task"]), terms, correct, scope(row["task"]), (user, assistant))
                    self.groups.setdefault(group, []).append(example)
                    self.frequency.update((group, term) for term in terms)

    def find(self, row: dict) -> tuple[dict, ...]:
        group = row["subject"], row["language"]
        options = self.groups.get(group, ())
        if not options:
            return ()
        terms = set(TERMS.findall(row["task"].casefold()))
        key = task_key(row["task"])
        correct = same_answer(row["correct_answer"], row["student_answer"])
        signature = scope(row["task"])
        weights = {term: math.log1p(len(options) / (1 + self.frequency[group, term]))
                   for term in sorted(terms)}
        query_weight = max(1.0, sum(weights.values()))
        best_score = 0.0
        best_match = ()
        for example in options:
            if correct != example.correct or key == example.key:
                continue
            shared = terms & example.terms
            if len(shared) < 2 or len(shared) / len(example.terms) < MIN_EXAMPLE_COVERAGE:
                continue
            if not compatible(signature, example.scope):
                continue
            coverage = sum(weights[term] for term in sorted(shared)) / query_weight
            length_penalty = min(1.0, len(terms) / len(example.terms)) ** 0.5
            score = coverage * length_penalty
            if score >= MIN_SCORE and score > best_score:
                best_score, best_match = score, example.messages
        return best_match
