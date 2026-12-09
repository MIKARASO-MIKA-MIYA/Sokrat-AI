"""Data checks for SFT targets. The official benchmark has its own rules."""

from __future__ import annotations

import ast
import operator
import re
import unicodedata
from fractions import Fraction


FIELDS = ("subject", "language", "task", "correct_answer", "student_answer")
TARGET_FIELDS = ("diagnosis", "hint_steps", "check_question")
SUBJECTS = ("chemistry", "informatics", "math", "physics")
LANGUAGES = ("kk", "ru")
KAZAKH = frozenset("әғқңөұүһі")
HYPOTHESIS = {"ru": "Возможная причина расхождения: ", "kk": "Жауаптағы айырманың ықтимал себебі: "}
CONFIRMATION = {"ru": "Ответ верный. ", "kk": "Жауабың дұрыс. "}
GRAPH_QUESTIONS = {
    "Найди хотя бы один другой путь и сравни его длину со своим ответом.":
        "Как длина хотя бы одного другого пути соотносится с твоим ответом?",
    "Кемінде бір басқа жолды тауып, оның ұзындығын жауабыңмен салыстыр.":
        "Басқа бір жолдың ұзындығы сенің жауабыңнан қысқа ма, ұзын ба, әлде тең бе?",
}

_UNICODE_MATH = str.maketrans({"−": "-", "–": "-", "≤": "<=", "≥": ">=", "·": "*", "×": "*", "÷": "/"})
_SCALAR = r"[+-]?[0-9]+(?:[.,][0-9]+)?(?:\s*/\s*[+-]?[0-9]+(?:[.,][0-9]+)?)?"
_NUMBERS = re.compile(rf"(?<![\w.,]){_SCALAR}(?![\w]|[.,][0-9])")
_UNITS = r"\s*(?:%|км/ч|м/с|моль/л|кдж|дж|кпа|ом|эв|кбайт|байт|литр|г|кг|мл|см|мм|м|л|в|с)?"
_RESULT = re.compile(r"(?:итог(?:овый ответ)?|результат|(?:верный|правильный) ответ|ответ|соңғы жауап|дұрыс жауап|нәтиже|жауап)\s*(?:[:=]|\bравен\b|\bтең\b)\s*([^;!?\n]+)")
_DECIMAL_WORD = {
    word: index for group in (
        ("ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять", "десять"),
        ("нөл", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз", "он"),
    ) for index, word in enumerate(group)
}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def folded(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).translate(_UNICODE_MATH).casefold().split())


def task_key(task: str) -> str:
    return folded(task)


def template_key(task: str) -> str:
    return re.sub(r"[0-9₀-₉⁰¹²³⁴⁵⁶⁷⁸⁹]+", "#", task_key(task))


def has_bad_unicode(text: str) -> bool:
    return "\ufffd" in text or any(unicodedata.category(char) in {"Cc", "Cf", "Cs"}
                                  and char not in "\n\r\t" for char in text)


def has_language(text: str, language: str) -> bool:
    # Positive evidence in natural-language prose, with mathematical notation allowed.
    prose = [word for word in re.findall(r"[^\W\d_]+", text.casefold())
             if sum("CYRILLIC" in unicodedata.name(char, "") for char in word) >= 2]
    return bool(prose) and (any(KAZAKH.intersection(word) for word in prose) == (language == "kk"))


def split_hints(raw: str) -> list[str]:
    return [piece.strip() for piece in raw.split(" | ")]


def scalar(text: str) -> Fraction | None:
    match = re.fullmatch(rf"({_SCALAR}){_UNITS}", folded(text))
    if not match:
        return None
    parts = match[1].replace(",", ".").replace(" ", "").split("/")
    try:
        value = Fraction(parts[0])
        return value / Fraction(parts[1]) if len(parts) == 2 else value
    except (ValueError, ZeroDivisionError):
        return None


def same_answer(left: str, right: str) -> bool:
    if folded(left) == folded(right):
        return True
    first, second = scalar(left), scalar(right)
    return (first is not None and first == second
            and re.sub(_SCALAR, "", folded(left)).strip() == re.sub(_SCALAR, "", folded(right)).strip())


def arithmetic(expression: str) -> Fraction | None:
    """Small, bounded numeric expressions only. Source and targets are never executed."""
    expression = expression.strip().replace(",", ".").replace("^", "**")
    if len(expression) > 60 or not re.fullmatch(r"[0-9 +*/().-]+", expression):
        return None

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if type(node.op) in _BINOPS:
                value = _BINOPS[type(node.op)](left, right)
            elif isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 10:
                value = left ** right.numerator
            else:
                raise ValueError
            if value.numerator.bit_length() <= 256 and value.denominator.bit_length() <= 256:
                return value
        raise ValueError

    try:
        node = ast.parse(expression, mode="eval").body
        return visit(node) if isinstance(node, ast.BinOp) else None
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None


def _matches_result(candidate: Fraction | None, correct: Fraction) -> bool:
    if candidate == correct:
        return True
    return (candidate is not None and candidate != 0 and correct != 0
            and candidate.denominator > 1 and correct.denominator > 1
            and abs(candidate - correct) / abs(correct) < Fraction(1, 200))


def leak_reasons(target: dict, correct: str, task: str) -> list[str]:
    """Flag literals, equivalent numbers and completed arithmetic without a student-correct exemption."""
    fields = [target["diagnosis"], *target["hint_steps"], target["check_question"]]
    haystack = folded(" ".join(fields))
    numeric = scalar(correct)
    if numeric is None:
        symbolic = re.sub(r"\s+", "", folded(correct)).replace(",", ".")
        condensed = re.sub(r"\s+", "", haystack).replace(",", ".")
        # Compact notation for intervals, inequalities and symbolic answer strings.
        if re.search(r"[();<>=∞]", symbolic) and symbolic in condensed:
            return ["symbolic_answer"]
        interval = re.fullmatch(r"\(([^;]+);([^;]+)\)", symbolic)
        if interval and (f"{interval[1]}<x<{interval[2]}" in condensed or f"{interval[2]}>x>{interval[1]}" in condensed):
            return ["equivalent_interval_answer"]
        if re.search(rf"(?<!\w){re.escape(folded(correct))}(?!\w)", haystack):
            return ["literal_answer"]
        return []

    exact = [m for m in _NUMBERS.finditer(haystack) if scalar(m[0]) == numeric]
    if exact:
        task_values = (scalar(m[0]) for m in _NUMBERS.finditer(folded(task)))
        # Equal constants are ambiguous without full semantic analysis; keep them out of SFT.
        return ["answer_also_in_task" if numeric in task_values else "literal_or_equivalent_answer"]

    for field in fields:
        normalized = folded(field)
        results = [match[1].strip() for match in _RESULT.finditer(normalized)]
        if re.search(r"[=≈]", normalized):
            results.append(re.split(r"[=≈]", normalized)[-1].strip())
        # Also catch multiple-part responses that end in a bare computed expression.
        results.append(normalized)
        for result in results:
            candidate = re.match(r"[0-9 +*/().^,-]+", result)
            if candidate and _matches_result(arithmetic(candidate[0].rstrip(" .,")), numeric):
                return ["computed_equivalent_answer"]
        for result in results[:-1]:
            first = re.match(r"[^\W\d_]+", result)
            if first and _DECIMAL_WORD.get(first[0]) == numeric:
                return ["answer_in_words"]
            candidate = next(_NUMBERS.finditer(result), None)
            if candidate and candidate.start() == 0 and _matches_result(scalar(candidate[0]), numeric):
                return ["rounded_equivalent_answer"]
    for match in _RESULT.finditer(haystack):
        candidate = match[1].strip()
        if _matches_result(arithmetic(candidate), numeric) or _DECIMAL_WORD.get(candidate) == numeric:
            return ["computed_or_spelled_across_fields"]
    return []


def target_errors(target: dict, language: str) -> list[str]:
    if set(target) != set(TARGET_FIELDS):
        return ["invalid_target_keys"]
    hints = target["hint_steps"]
    if not isinstance(hints, list) or not 2 <= len(hints) <= 4:
        return ["wrong_hint_count"]
    texts = [target["diagnosis"], *hints, target["check_question"]]
    if any(not isinstance(value, str) or not value.strip() for value in texts):
        return ["empty_target_field"]
    reasons = []
    if any(has_bad_unicode(value) for value in texts):
        reasons.append("invalid_target_unicode")
    if any(token in text for text in texts for token in ("<|", "<think>", "</think>")):
        reasons.append("chat_control_token_in_target")
    if len(set(map(folded, hints))) != len(hints) or any(len(hint.split()) < 2 for hint in hints):
        reasons.append("unhelpful_hint")
    if "?" not in texts[-1]:
        reasons.append("missing_question")
    if not has_language(" ".join(texts), language):
        reasons.append("suspicious_target_language")
    return reasons
