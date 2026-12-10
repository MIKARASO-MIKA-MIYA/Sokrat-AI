import json
import math
import os
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import requests
import app.tutor as runtime
from training.quality import same_answer, has_language, task_key

ROOT = Path("/project")
STAGE = ROOT / "docs/reports/stage-05"
CASES = json.loads((STAGE / "development.json").read_text(encoding="utf-8"))
LANGUAGE = {"ru":"Привяжи диагноз к различию между двумя ответами. Сначала проверь, что формула относится к условию и единицы согласованы. Дай два коротких шага в порядке выполнения и один вопрос о ключевом шаге. Пиши по-русски. Когда причина неясна, предложи конкретную проверку вместо догадки.","kk":"Қате себебін ықтимал нұсқа ретінде айт. Формуланың есеп шартына және өлшем бірліктеріне сай екенін тексер. Оқушы орындайтын екі қысқа қадамды ретімен жаз. Негізгі қадамды тексеретін бір сұрақ қой. Қазақша табиғи жаз. Себебі анық болмаса, нақты тексеру жолын ұсын."}
SUBJECT = {"ru":{"math":"Проверь знаки, допустимые значения и порядок действий.","physics":"Свяжи данные с законом, проверь размерность.","chemistry":"Различай массу, количество вещества и концентрацию. Учитывай коэффициенты.","informatics":"Проверь начальное состояние, условие и границу либо проследи одну операцию."},"kk":{"math":"Таңбаларды, анықталу облысын және амалдардың ретін тексер.","physics":"Берілген шамаларды физикалық заңмен байланыстыр, өлшем бірліктерін тексер.","chemistry":"Масса, зат мөлшері мен концентрацияны ажырат, коэффициенттерді ескер.","informatics":"Бастапқы күйді, шарт пен шекараны тексер немесе бір әрекетті қадағала."}}
from concepts_experiment import concept_note

MODE = os.environ["EXPERIMENT"]
SESSION = requests.Session()
SESSION.trust_env = False

def tokens(text):
    return set(re.findall(r"[^\W\d_]{2,}|[+→⇌∫−*/=]", text.casefold()))

def load_examples():
    if MODE != "retrieval":
        return {}, {}
    groups = {}
    counts = Counter()
    with (ROOT / "data/prepared/train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            messages = json.loads(line)["messages"]
            row = json.loads(messages[1]["content"])
            group = (row["subject"], row["language"])
            words = tokens(row["task"])
            groups.setdefault(group, []).append((row, words, messages[1:]))
            counts.update((group, word) for word in words)
    return groups, counts

GROUPS, FREQUENCY = load_examples()

def retrieve(row):
    group = (row["subject"], row["language"])
    options = GROUPS.get(group, [])
    terms = tokens(row["task"])
    weight = {term: math.log1p(len(options) / (1 + FREQUENCY[group, term])) for term in terms}
    target = same_answer(row["correct_answer"], row["student_answer"])
    query_weight = max(1, sum(weight.values()))
    selected = (0.0, None)
    for example, words, messages in options:
        if target != same_answer(example["correct_answer"], example["student_answer"]):
            continue
        if task_key(example["task"]) == task_key(row["task"]):
            continue
        shared = terms & words
        score = sum(weight[word] for word in shared) / query_weight
        score *= min(1, len(terms) / max(1, len(words))) ** 0.5
        if len(shared) >= 2 and score > selected[0]:
            selected = score, messages
    return selected

class Probe(runtime.LlamaCppBackend):
    def generate(self, row, fewshot):
        messages = runtime.build_messages(row, [])
        self.selected = None
        if MODE == "guide":
            lang = row["language"]
            messages[0]["content"] += " " + LANGUAGE[lang] + " " + SUBJECT[lang][row["subject"]]
        elif MODE == "grounded":
            fact = concept_note(row)
            if fact:
                label = "Есепке қатысты ереже: " if row["language"] == "kk" else "Правило для этой задачи: "
                messages[0]["content"] += " " + label + fact
                self.selected = {"task": fact}
        elif MODE == "conservative":
            example = self.examples.find(row)
            if example:
                messages[1:1] = example
                self.selected = {"task": json.loads(example[0]["content"])["task"]}
        elif MODE == "retrieval":
            score, example = retrieve(row)
            if score >= 0.28 and example:
                messages[1:1] = example
                self.selected = {"score": score, "task": json.loads(example[0]["content"])["task"]}
        response = SESSION.post(self.url + "/v1/chat/completions", timeout=(1,24), json={
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object", "schema": runtime.RESPONSE_SCHEMA},
        })
        response.raise_for_status()
        self.completion = response.json()
        choice = self.completion["choices"][0]
        return choice["message"]["content"]

def main():
    tutor = runtime.Tutor("llamacpp")
    tutor.backend = Probe()
    start = time.monotonic()
    while not tutor.is_ready():
        if time.monotonic() - start > 55:
            raise RuntimeError("llama-server not ready")
        time.sleep(0.2)
    data = []
    for case in CASES:
        started = time.monotonic()
        result, raw = tutor.answer(case)
        delay = time.monotonic() - started
        actual = result.to_dict() if result else None
        release = tutor.backend.completion
        fallback = runtime.RuleBackend().answer(case).to_dict()
        row = {"case": case, "answer": actual, "raw": raw, "retrieval": tutor.backend.selected,
               "valid": actual is not None, "fallback": actual == fallback,
               "leak": bool(result and runtime.response_leaks(result, case)),
               "language": bool(result and has_language(result.text(), case["language"])),
               "finish": release["choices"][0]["finish_reason"], "usage": release["usage"], "latency_s": delay}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        data.append(row)
    mem = Path("/sys/fs/cgroup/memory.peak").read_text().strip()
    print(json.dumps({"mode": MODE, "cases":len(data),"json":sum(r["valid"] for r in data),
                      "fallback":sum(r["fallback"] for r in data),"leaks":sum(r["leak"] for r in data),
                      "language":sum(r["language"] for r in data),"retrieved":sum(bool(r["retrieval"]) for r in data),
                      "mean_s":statistics.mean(r["latency_s"] for r in data),"memory_peak_bytes":mem}), flush=True)

if __name__ == "__main__":
    main()
