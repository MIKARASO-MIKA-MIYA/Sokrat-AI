import json
import math
import re
from collections import Counter
from pathlib import Path

from training.quality import same_answer, task_key

DEFAULT_EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "prepared" / "train.jsonl"
MIN_SCORE = 0.50
TERMS = re.compile(r"[^\W\d_]{2,}|[+→⇌∫−*/=]")


class ExampleIndex:
    def __init__(self, path: Path = DEFAULT_EXAMPLES):
        self.groups = {}
        self.frequency = Counter()
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    _, user, assistant = json.loads(line)["messages"]
                    row = json.loads(user["content"])
                    group = row["subject"], row["language"]
                    terms = set(TERMS.findall(row["task"].casefold()))
                    correct = same_answer(row["correct_answer"], row["student_answer"])
                    item = task_key(row["task"]), terms, correct, (user, assistant)
                    self.groups.setdefault(group, []).append(item)
                    self.frequency.update((group, term) for term in terms)

    def find(self, row: dict) -> tuple[dict, ...]:
        group = row["subject"], row["language"]
        options = self.groups.get(group, ())
        if not options:
            return ()
        terms = set(TERMS.findall(row["task"].casefold()))
        key = task_key(row["task"])
        correct = same_answer(row["correct_answer"], row["student_answer"])
        weights = {term: math.log1p(len(options) / (1 + self.frequency[group, term]))
                   for term in sorted(terms)}
        query_weight = max(1.0, sum(weights.values()))
        best_score = 0.0
        best_match = ()
        for example_key, example_terms, example_correct, messages in options:
            if correct != example_correct or key == example_key:
                continue
            shared = terms & example_terms
            if len(shared) < 2:
                continue
            coverage = sum(weights[term] for term in sorted(shared)) / query_weight
            length_penalty = min(1.0, len(terms) / len(example_terms)) ** 0.5
            score = coverage * length_penalty
            if score >= MIN_SCORE and score > best_score:
                best_score, best_match = score, messages
        return best_match
