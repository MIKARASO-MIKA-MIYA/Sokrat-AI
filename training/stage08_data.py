from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict, deque
from copy import deepcopy
from pathlib import Path

from training.prepare import FIELDS, ROOT, input_record, json_string, load_source, write_jsonl
from training.quality import CONFIRMATION, HYPOTHESIS, same_answer
from training.settings import hash_file, load_config, load_split, write_json
from training.source_checks import SOLVERS, agrees, source_reasons
from training.validate import validate_example, verify_no_overlap


PLAN = Path(__file__).with_name("stage08_config.json")
LOOP = "мёртвая петля"
CODE = "дополнительный код"
ACID = "pH сильной кислоты"
NEGATIVE_CODE = re.compile(r"(?<!\w)[−-]([1-9][0-9]{0,2})(?!\d)")
TRANSFER = {
    "ru": "Почему при проверке дополнительного кода отбрасывают перенос за старший разряд?",
    "kk": "Қосымша кодты тексергенде неге ең үлкен разрядтан асқан тасымалды алып тастайды?",
}
CODE_TEACHING = {
    "ru": ("Могли получиться только инвертированные биты. Проверь, какой шаг остаётся после инверсии.",
           ["Запиши модуль числа в двоичной системе с заданной шириной", "Инвертируй все разряды и прибавь единицу в пределах той же ширины"]),
    "kk": ("Тек биттер терістелген болуы мүмкін. Терістеуден кейін қандай қадам қалатынын тексер.",
           ["Санның модулін берілген разряд санымен екілік түрде жаз", "Барлық битті терістеп, сол разряд саны шегінде бірді қос"]),
}
VARIANT_RULES = {
    "производная сложной функции": (
        "chain_rule",
        {"ru": ("Мог выпасть множитель, появляющийся при дифференцировании внутренней функции.",
                ["Раздели выражение на внешнюю степенную и внутреннюю линейную функции",
                 "Умножь производную внешней функции на производную внутренней до подстановки аргумента"],
                "При каком виде внутренней функции дополнительный множитель всегда равен единице?"),
         "kk": ("Ішкі функцияның туындысынан шығатын көбейткіш ескерілмеген болуы мүмкін.",
                ["Өрнекті сыртқы дәрежелік және ішкі сызықтық функцияларға жікте",
                 "Аргументті қоймас бұрын сыртқы функцияның туындысын ішкі функцияның туындысына көбейт"],
                "Ішкі функцияның туындысы қандай жағдайда бірге тең болады?")},
    ),
    "смешанное соединение резисторов": (
        "parallel_as_series",
        {"ru": ("Могли сложиться сопротивления всех резисторов как при последовательном соединении.",
                ["Найди ветви, между которыми одинаковое напряжение",
                 "Сложи обратные сопротивления этих ветвей, затем учти последовательный участок"],
                "Как эквивалентное сопротивление параллельной пары связано с меньшим сопротивлением ветви?"),
         "kk": ("Барлық кедергілер тізбектей жалғанғандай қосылған болуы мүмкін.",
                ["Кернеуі бірдей тармақтарды анықта",
                 "Осы тармақтардың кері кедергілерін қосып, тізбектей тұрған бөлікті бөлек ескер"],
                "Параллель бөліктің балама кедергісі кіші тармақ кедергісімен қалай салыстырылады?")},
    ),
    "КПД цикла Карно": (
        "carnot_celsius",
        {"ru": ("Отношение температур могло быть вычислено по шкале Цельсия.",
                ["Переведи обе температуры в абсолютную шкалу",
                 "Составь отношение температуры холодного резервуара к температуре горячего"],
                "Почему одинаковая разность температур по Цельсию ещё не означает одинаковый КПД?"),
         "kk": ("Температуралардың қатынасы Цельсий шкаласымен алынған болуы мүмкін.",
                ["Екі температураны да абсолют температура шкаласына ауыстыр",
                 "Суық резервуар температурасының ыстық резервуар температурасына қатынасын құр"],
                "Цельсий бойынша температура айырмасы бірдей болса, неге ПӘК міндетті түрде бірдей болмайды?")},
    ),
    "константа равновесия": (
        "kc_exponents",
        {"ru": ("При записи выражения могли потеряться степени концентраций.",
                ["Размести концентрации продуктов в числителе, а реагентов в знаменателе",
                 "Возьми степени из коэффициентов реакции и только затем подставь концентрации"],
                "Что меняется в выражении, если все коэффициенты сбалансированной реакции удвоить?"),
         "kk": ("Өрнекте концентрациялардың дәрежелері ескерілмеген болуы мүмкін.",
                ["Өнімдердің концентрацияларын алымға, реагенттерді бөлімге жаз",
                 "Дәрежелерді реакция коэффициенттерінен алып, содан кейін концентрацияларды қой"],
                "Теңестірілген реакцияның барлық коэффициенті екі еселенсе, өрнек қалай өзгереді?")},
    ),
}
LOOP_TEACHING = {
    "ru": ["Свяжи скорость в верхней точке с движением по окружности",
           "Для предельного контакта приравняй реакцию опоры к нулю",
           "Свяжи энергию при старте и в верхней точке, отсчитывая высоты от одной отметки"],
    "kk": ["Жоғарғы нүктедегі жылдамдықты шеңбер бойымен қозғалыспен байланыстыр",
           "Жанасу шегінде тіректің реакция күші нөлге тең екенін ескер",
           "Биіктіктерді бір деңгейден есептеп, бастапқы және жоғарғы нүктедегі энергияларды байланыстыр"],
}
LOOP_CHECK = {
    "ru": "Какое условие на реакцию опоры соответствует предельному контакту в верхней точке?",
    "kk": "Жоғарғы нүктеде жанасу шегінде тіректің реакция күшіне қандай шарт қойылады?",
}
HCL_TEACHING = {
    "ru": (
        "Сопоставь pH с концентрацией ионов водорода после возможного разбавления.",
        "Стоит проверить концентрацию ионов водорода после разбавления и знак логарифма.",
        ["Запиши полную диссоциацию HCl и установи отношение числа ионов H⁺ к числу частиц кислоты",
         "Учти объём раствора после разбавления и используй pH = −lg[H⁺]"],
        "В какую сторону изменится pH при дальнейшем разбавлении водой?",
    ),
    "kk": (
        "pH мәнін сұйылтудан кейінгі сутек иондарының концентрациясымен байланыстыр.",
        "Сұйылтудан кейінгі сутек иондарының концентрациясын және логарифмнің таңбасын тексер.",
        ["HCl толық диссоциациясын жазып, H⁺ иондары мен қышқыл бөлшектері сандарының қатынасын анықта",
         "Сұйылтудан кейінгі ерітінді көлемін ескеріп, pH = −lg[H⁺] формуласын пайдалан"],
        "Ерітіндіні сумен тағы сұйылтқанда pH қай бағытқа өзгереді?",
    ),
}
HCL_MISMATCH = re.compile(r"H[₂2]SO[₄4]|дв[ауеё].*протон|екі.*протон", re.I)
BUBBLE_QUESTION = {
    "ru": "Почему один обмен соседних элементов в неверном порядке устраняет одну инверсию?",
    "kk": "Реті бұзылған көршілес элементтерді ауыстырғанда неге бір инверсия жойылады?",
}


def key(row):
    return tuple(row[field] for field in FIELDS)


def update_target(entry, target):
    revised = deepcopy(entry)
    revised["messages"][2]["content"] = json_string(target)
    return revised


def semantic_target(topic, row, target):
    language = row["language"]
    if topic == ACID and "HCl" in row["task"] and HCL_MISMATCH.search(json_string(target)):
        confirmation, hypothesis, hints, question = HCL_TEACHING[language]
        correct = same_answer(row["student_answer"], row["correct_answer"])
        prefix, diagnosis = (CONFIRMATION[language], confirmation) if correct else (HYPOTHESIS[language], hypothesis)
        return {"diagnosis": f"{prefix} {diagnosis}", "hint_steps": hints, "check_question": question}, "hcl_wrong_acid"
    if topic == CODE and not target["check_question"].strip().endswith("?"):
        return {**target, "check_question": TRANSFER[language]}, "code_check_supplied_solution"
    if topic == LOOP:
        return {**target, "hint_steps": LOOP_TEACHING[language], "check_question": LOOP_CHECK[language]}, "loop_contact_and_transfer"
    if topic == "число обменов в сортировке пузырьком" and re.search(
        r"сравнен|салыстыр", target["check_question"], re.I
    ):
        return {**target, "check_question": BUBBLE_QUESTION[language]}, "bubble_transfer_without_implementation"
    return target, None


def coded_alternative(row):
    language = row["language"]
    match = NEGATIVE_CODE.search(row["task"])
    if not match or not 1 <= (magnitude := int(match[1])) <= 128:
        return None
    if not re.search(r"\b8[ -](?:бит|bit)", row["task"]):
        return None
    if row["correct_answer"] != f"{(-magnitude) & 255:08b}":
        return None
    diagnosis, hints = CODE_TEACHING[language]
    return f"{magnitude ^ 255:08b}", "twos_complement_no_increment", (diagnosis, hints, TRANSFER[language])


def variant(entry, row, topic):
    language = row["language"]
    if not same_answer(row["student_answer"], row["correct_answer"]):
        return None
    if topic == CODE:
        alternative = coded_alternative(row)
        if alternative is None:
            return None
        mistake, error, teaching = alternative
    else:
        error, feedback = VARIANT_RULES[topic]
        result = SOLVERS[row["subject"]](topic, row["task"].replace("−", "-"), language)
        if result.alternative is None or not agrees(row["correct_answer"], result.result, result.decimals):
            return None
        mistake = str(result.alternative) if result.decimals is None else f"{float(result.alternative):.{result.decimals}f}"
        if language == "kk":
            mistake = mistake.replace(".", ",")
        teaching = feedback[language]
    if same_answer(row["correct_answer"], mistake):
        return None
    user = {**row, "student_answer": mistake}
    diagnosis, hints, question = teaching
    new = update_target(entry, {"diagnosis": f"{HYPOTHESIS[language]} {diagnosis}", "hint_steps": hints,
                                "check_question": question})
    new["messages"][1]["content"] = json_string(user)
    return new, user, error


def distribution(records):
    counts = Counter((row["subject"], row["language"], error) for _, row, _, error in records)
    return {"|".join(group): value for group, value in sorted(counts.items())}


def curriculum(records, seed):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for entry, row, band, error in records:
        buckets[band, row["subject"], row["language"], error].append(entry)
    schedule = []
    for band in sorted({key[0] for key in buckets}):
        queues = []
        for group in sorted(key for key in buckets if key[0] == band):
            batch = buckets[group]
            rng.shuffle(batch)
            queues.append(deque(batch))
        while queues:
            schedule.extend(queue.popleft() for queue in queues)
            queues = [queue for queue in queues if queue]
    return schedule


def prepare(output: Path):
    config = load_config()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    originals, digest = load_source(config)
    assert digest == config["source_sha256"]
    metadata = {}
    for source in originals:
        sig = key(input_record(source))
        if sig in metadata and any(source[f] != metadata[sig][f] for f in ("topic", "level", "error_type")):
            raise ValueError("Conflicting topic metadata for the same source example")
        metadata[sig] = source
    existing = set(metadata)
    revisions, omissions, stats, datasets, synthetic = [], [], {}, {}, []
    augmented_count = Counter()
    audit_issues = Counter()
    for split in ("train", "validation"):
        records = []
        legacy = load_split(config, split)
        for line, entry in enumerate(legacy, 1):
            row = validate_example(entry, config)
            info = metadata[key(row)]
            problems = source_reasons(info)
            if problems:
                omissions.append({"split": split, "line": line, "topic": info["topic"], "reasons": problems})
                continue
            target = json.loads(entry["messages"][2]["content"])
            if not target["check_question"].strip().endswith("?"):
                audit_issues[split + "|question_has_trailing_statement"] += 1
            if re.search(r"(?<!\w)(ты|сен)\s+\w+", target["diagnosis"], re.I):
                audit_issues[split + "|diagnosis_mentions_student_action"] += 1
            revised, reason = semantic_target(info["topic"], row, target)
            if reason:
                fixed = update_target(entry, revised)
                validate_example(fixed, config)
                entry = fixed
                revisions.append({"split": split, "line": line, "rule": reason, "language": row["language"],
                                  "before": target, "after": revised})
            band = (int(info["level"] == "вуз"), int(not same_answer(row["student_answer"], row["correct_answer"])))
            error = info["error_type"] or "unlabelled"
            records.append((entry, row, band, error))
            group = f"{row['subject']}|{row['language']}"
            if split == "train" and info["topic"] in {CODE, *VARIANT_RULES} and augmented_count[group] < 4:
                alternative = variant(entry, row, info["topic"])
                if alternative and key(alternative[1]) not in existing:
                    example, new_row, synthetic_error = alternative
                    validate_example(example, config)
                    existing.add(key(new_row))
                    augmented_count[group] += 1
                    records.append((example, new_row, (band[0], 1), synthetic_error))
                    synthetic.append({"train_line": line, "group": group, "topic": info["topic"], "rule": synthetic_error})
        stats[split] = {"original_records": len(legacy), "records": len(records), "distribution": distribution(records),
                        "bands": dict(Counter(f"{level}-{difficulty}" for _, _, (level, difficulty), _ in records))}
        datasets[split] = records
    verify_no_overlap(*[[row for _, row, _, _ in datasets[split]] for split in ("train", "validation")])
    output.mkdir(parents=True, exist_ok=False)
    partitions = {"train": curriculum(datasets["train"], plan["seed"]),
                  "validation": [entry for entry, _, _, _ in datasets["validation"]],
                  "anchor": load_split(config, "validation")}
    for split, entries in partitions.items():
        path = output / f"{split}.jsonl"
        write_jsonl(path, entries)
        digest_value = hash_file(path)
        if digest_value != plan["prepared_sha256"][split]:
            raise ValueError(f"Rebuilt Stage 08 split differs from the frozen manifest: {split}")
        stats.setdefault(split, {}).update({"records": len(entries), "sha256": digest_value})
    write_json(output / "audit.json", {"source_sha256": digest, "plan_sha256": hash_file(PLAN), "splits": stats,
                                      "audit_flags": dict(audit_issues), "corrections": revisions,
                                      "omissions": omissions, "synthesized": dict(augmented_count), "synthetic_source": synthetic})
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
