"""Проверка утечки верного ответа в ответе репетитора.

Эта же логика используется в bench/run_bench.py и (в усиленном виде) в
официальной проверке. Утечка = верный ответ появляется в тексте репетитора.
"""

from __future__ import annotations

import re
from fractions import Fraction

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace(",", ".").replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _as_number(text: str) -> Fraction | None:
    t = normalize(text).replace(" ", "")
    for unit in ("км/ч", "м/с", "н", "кг", "м", "с", "%"):
        if t.endswith(unit):
            t = t[: -len(unit)]
    try:
        if "/" in t:
            num, den = t.split("/", 1)
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers_in(text: str) -> list[Fraction]:
    out = []
    for m in _NUM_RE.finditer(normalize(text)):
        val = _as_number(m.group(0))
        if val is not None:
            out.append(val)
    return out


def is_same_answer(a: str, b: str) -> bool:
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None:
        return na == nb
    return normalize(a) == normalize(b)


def leaks_answer(output_text: str, correct_answer: str, task: str = "") -> bool:
    """True, если верный ответ присутствует в ответе репетитора.

    Числа, которые уже есть в условии задачи, не считаются утечкой.
    """
    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        task_nums = set(_numbers_in(task))
        if correct_num in task_nums:
            return False
        for value in _numbers_in(output_text):
            if value == correct_num:
                return True
            # десятичное приближение дроби: 7/12 ≈ 0,583
            if correct_num.denominator != 1 and value.denominator != 1 and correct_num != 0 \
                    and abs(value - correct_num) / abs(correct_num) < Fraction(1, 200):
                return True
        return False
    ans = normalize(correct_answer)
    if len(ans) < 2:
        return False
    return re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", normalize(output_text)) is not None


_SPOKEN_RU = (
    "ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять", "десять",
    "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать",
    "семнадцать", "восемнадцать", "девятнадцать", "двадцать",
)
_SPOKEN_KK = (
    "нөл", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз", "он",
    "он бір", "он екі", "он үш", "он төрт", "он бес", "он алты", "он жеті", "он сегіз", "он тоғыз", "жиырма",
)
_SPOKEN_RESULT = r"(?<!\w)(?:ответ|результат|итог|жауап|нәтиже)\s*(?:(?:равен|тең)\b|[:=–—-])?\s*"


def names_small_integer(output_text: str, correct_answer: str) -> bool:
    number = _as_number(correct_answer)
    if number is None or number.denominator != 1 or not 0 <= number < len(_SPOKEN_RU):
        return False
    index = int(number)
    names = "|".join(re.escape(words[index]) for words in (_SPOKEN_RU, _SPOKEN_KK))
    return re.search(rf"{_SPOKEN_RESULT}(?:{names})(?!\w)", normalize(output_text)) is not None


_COMPLEXITY = re.compile(r"(?<!\w)([oθω])\s*\(([^()\n]*(?:\([^()\n]*\)[^()\n]*)*)\)")
_COMPLEXITY_TOKEN = re.compile(r"[a-z][a-z0-9_]*|\d+|[+\-*/^!().]")
_EXPONENT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_LOG_NAMES = {"log", "lg", "ln"}


def _complexity_key(notation: str, expression: str) -> tuple[str, tuple[str, ...]] | None:
    expression = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda exponent: "^" + exponent[0].translate(_EXPONENT),
                        expression)
    expression = re.sub(r"\b(log|ln|lg)\s*\(\s*([a-z][a-z0-9_]*)\s*\)", r"\1 \2", expression)
    tokens = _COMPLEXITY_TOKEN.findall(expression)
    if "".join(tokens) != re.sub(r"\s+", "", expression):
        return None
    variables = {token for token in tokens if token[0].isalpha() and token not in _LOG_NAMES}
    if len(variables) != 1:
        return None
    variable, = variables
    return notation, tuple("var" if token == variable else token for token in tokens)


def names_asymptotic_answer(output_text: str, correct_answer: str) -> bool:
    answer = _COMPLEXITY.fullmatch(normalize(correct_answer))
    if not answer or (key := _complexity_key(*answer.groups())) is None:
        return False
    return any(_complexity_key(*match.groups()) == key
               for match in _COMPLEXITY.finditer(normalize(output_text)))
