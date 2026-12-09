"""Recalculate the worksheet families in the pinned train.csv, without executing task text."""

from __future__ import annotations

import heapq
import ipaddress
import itertools
import math
import re
from dataclasses import dataclass
from fractions import Fraction

from training.quality import folded, same_answer, scalar


NUMBER = r"[+-]?[0-9]+(?:[.,][0-9]+)?"
SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SUPERSCRIPT = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")
MASSES = {"H": 1, "C": 12, "O": 16, "N": 14, "S": 32, "Na": 23, "Cl": 35.5,
          "Ca": 40, "P": 31, "Mg": 24, "Al": 27, "Fe": 56, "Cu": 64, "Zn": 65.4,
          "Ni": 58.7, "K": 39, "Si": 28, "Ba": 137, "I": 127, "F": 19, "Mn": 55}


class Review(ValueError):
    """A source condition cannot support an unambiguous automatic check."""


@dataclass(frozen=True)
class Calculation:
    result: int | float | Fraction | str
    decimals: int | None = None
    alternative: int | float | Fraction | str | tuple[int, ...] | None = None
    error: str | None = None


def match(pattern: str, text: str) -> re.Match:
    result = re.search(pattern, text)
    if result is None:
        raise Review("unrecognized_task_form")
    return result


def number(text: str) -> Fraction:
    return Fraction(re.sub(r"\s+", "", text).replace(",", ".").replace("−", "-"))


def values(text: str) -> list[Fraction]:
    return [number(n) for n in re.findall(NUMBER, text)]


def unit_values(text: str, unit: str) -> list[Fraction]:
    return [number(n) for n in re.findall(rf"({NUMBER})\s*(?:{unit})(?![\w/])", text)]


def agrees(reported: str, expected, places: int | None) -> bool:
    if isinstance(expected, tuple):
        return any(agrees(reported, value, places) for value in expected)
    if isinstance(expected, str):
        return re.sub(r"\s+", "", folded(reported)) == re.sub(r"\s+", "", folded(expected))
    actual = scalar(reported)
    if actual is None:
        return False
    if places is None:
        return actual == expected
    return abs(float(actual) - float(expected)) <= 0.5 * 10 ** (-places) + 1e-10


def math_task(topic: str, task: str, language: str) -> Calculation:
    match topic:
        case "замечательный предел":
            a, b = map(int, match(r"(?:sin|tg|tan)\(([0-9]+)x\)\s*/\s*\(([0-9]+)x\)", task).groups())
            return Calculation(Fraction(a, b), alternative=1)
        case "интегрирование по частям":
            end, coefficient = match(r"∫₀\^([0-9]+) x·e\^\((-?[0-9]*)x\)", task).groups()
            b = int(end)
            a = -1 if coefficient == "-" else int(coefficient or 1)
            boundary = b * math.exp(a * b) / a
            return Calculation(boundary - (math.exp(a * b) - 1) / a**2, 2, boundary)
        case "логарифмическое неравенство с основанием меньше 1":
            shift_sign, shift_abs, exponent = match(r"log₀,₅\(x(?: ([+-]) ([0-9]+))?\) > (-?[0-9]+)", task).groups()
            shift = int(shift_sign + shift_abs) if shift_sign else 0
            power = int(exponent)
            limit = Fraction(1, 2) ** power - shift
            return Calculation(f"({-shift}; {limit})", alternative=f"({limit}; +∞)")
        case "логарифмическое уравнение и ОДЗ":
            s1, x1, s2, x2, exponent = match(
                r"log₂\(x(?: ([+-]) ([0-9]+))?\) \+ log₂\(x(?: ([+-]) ([0-9]+))?\) = (-?[0-9]+)", task).groups()
            a = -int(s1 + x1) if s1 else 0
            b = -int(s2 + x2) if s2 else 0
            power = int(exponent)
            discriminant = (a - b) ** 2 + 4 * 2**power
            root = math.isqrt(discriminant)
            if root**2 != discriminant:
                raise Review("unrecognized_task_form")
            lower, upper = Fraction(a + b - root, 2), Fraction(a + b + root, 2)
            return Calculation(upper, alternative=f"{lower}; {upper}")
        case "модуль степени комплексного числа":
            real, sign, imag, power = match(r"\((-?[0-9]+)\s*([+-])\s*([0-9]+)i\)\^([0-9]+)", task).groups()
            a, b, n = int(real), int(imag), int(power)
            return Calculation(math.hypot(a, b) ** n, 2, (abs(a) + b) ** n)
        case "определённый интеграл степенной функции":
            upper, factor, exponent = match(r"∫₀\^([0-9]+) ([0-9]*)x\^([0-9]+)", task).groups()
            upper, coefficient, exponent = int(upper), int(factor or 1), int(exponent)
            return Calculation(Fraction(coefficient * upper ** (exponent + 1), exponent + 1),
                               alternative=Fraction(coefficient * upper ** (exponent + 1), exponent))
        case "производная сложной функции":
            x = int(match(r"f′\((-?[0-9]+)\)", task)[1])
            a, sign, b, n = match(r"f\(x\) = \((-?[0-9]+)x ([+-]) ([0-9]+)\)\^([0-9]+)", task).groups()
            outer = int(n) * (int(a) * x + int(sign + b)) ** (int(n) - 1)
            return Calculation(outer * int(a), alternative=outer)
        case "сочетания и размещения":
            k, n = sorted(map(int, values(task)))
            return Calculation(math.comb(n, k), alternative=math.perm(n, k))
        case "сумма геометрической прогрессии":
            initial, ratio, terms = map(int, values(task))
            return Calculation(sum(initial * ratio**i for i in range(terms)),
                               alternative=sum(initial * ratio**i for i in range(terms + 1)))
        case "схема Бернулли":
            prob = number(match(r"([0-9]+/[0-9]+)", task)[1])
            k, n = map(int, values(task.split(".", 1)[1]))
            if language == "kk":
                n, k = k, n
            base = prob**k * (1 - prob) ** (n - k)
            return Calculation(math.comb(n, k) * base, 3, base)
        case "тригонометрическое уравнение на отрезке":
            multiplier = int(match(r"sin\(([0-9]+)x\)", task)[1])
            endpoints = match(r"\[([^;]+);\s*([^\]]+)\]", task).groups()
            def pi_coefficient(text: str) -> int:
                value = text.strip().replace("π", "")
                return {"": 1, "-": -1}[value] if value in {"", "-"} else int(value)
            lower, upper = map(pi_coefficient, endpoints)
            return Calculation(multiplier * (upper - lower) + 1, alternative=multiplier * (upper - lower) - 1)
        case "формула Байеса":
            prior, sensitivity, false_positive = unit_values(task, "%")
            positive_from_sick = prior * sensitivity
            return Calculation(100 * positive_from_sick / (positive_from_sick + (100 - prior) * false_positive),
                               1, sensitivity)
    raise Review("unsupported_topic")


def physics_task(topic: str, task: str, language: str) -> Calculation:
    match topic:
        case "дальность полёта тела, брошенного под углом":
            v, angle, g = values(task)
            alpha = math.radians(angle)
            return Calculation(v**2 * math.sin(2 * alpha) / g, 1, v**2 * math.sin(alpha) / g)
        case "закон радиоактивного распада":
            period, initial, time = values(task)
            return Calculation(initial * 2 ** (-time / period), 0, initial / (2 * time / period))
        case "КПД цикла Карно":
            hot, cold = values(task)
            return Calculation(100 * (hot - cold) / (hot + 273), 1, 100 * (hot - cold) / hot)
        case "мёртвая петля":
            radius, = values(task)
            return Calculation(radius * Fraction(5, 2), 2, radius * 2)
        case "неупругий удар":
            first, second = unit_values(task, "кг")
            velocity, = unit_values(task, "м/с")
            return Calculation(first * velocity / (first + second), 2, velocity * math.sqrt(first / (first + second)))
        case "период пружинного маятника":
            mass, spring = values(task)
            return Calculation(2 * math.pi * math.sqrt(mass / spring), 2, 2 * math.pi * math.sqrt(spring / mass))
        case "разрядка конденсатора":
            capacity, = unit_values(task, "мкФ")
            voltage, = unit_values(task, "В")
            resistance, = unit_values(task, "кОм")
            time, = unit_values(task, "с")
            result = voltage * math.exp(-1000 * time / (capacity * resistance))
            return Calculation(result, 2, voltage - result)
        case "смешанное соединение резисторов":
            first, second, series = values(task)
            return Calculation(first * second / (first + second) + series, 2, first + second + series)
        case "уравнение Менделеева — Клапейрона":
            volume, = unit_values(task, "л")
            amount, = unit_values(task, "моль")
            temperature, = unit_values(task, "°[CС]")
            constant = number(match(rf"R\s*=\s*({NUMBER})", task)[1])
            return Calculation(amount * constant * (temperature + 273) / volume, 1,
                               amount * constant * temperature / volume)
        case "формула тонкой линзы":
            first, second = values(task)
            distance, focus = (first, second) if language == "ru" else (second, first)
            return Calculation(focus * distance / (distance - focus), 1, focus * distance / (distance + focus))
        case "фотоэффект":
            work, wavelength, hc = values(task)
            energy = hc / wavelength
            if energy < work:
                raise Review("below_photoelectric_threshold")
            return Calculation(energy - work, 2, energy + work)
    raise Review("unsupported_topic")


def graph_distances(task: str) -> Calculation:
    edges = list(re.finditer(r"([A-Z])–([A-Z]):\s*([0-9]+)", task))
    if not edges:
        raise Review("unrecognized_task_form")
    start, end = re.findall(r"\b[A-Z]\b", task[edges[-1].end():])
    adjacent = {}
    for edge in edges:
        left, right, weight = edge.groups()
        adjacent.setdefault(left, []).append((int(weight), right))
        adjacent.setdefault(right, []).append((int(weight), left))

    def greedy(vertex: str, visited: frozenset[str]) -> set[int]:
        if vertex == end:
            return {0}
        choices = [(weight, neighbor) for weight, neighbor in adjacent[vertex] if neighbor not in visited]
        if not choices:
            return set()
        minimum = min(weight for weight, _ in choices)
        return {weight + tail for weight, neighbor in choices if weight == minimum
                for tail in greedy(neighbor, visited | {neighbor})}

    queue = [(0, start)]
    seen = set()
    while queue:
        distance, vertex = heapq.heappop(queue)
        if vertex == end:
            return Calculation(distance, alternative=tuple(sorted(greedy(start, frozenset({start})))))
        if vertex not in seen:
            seen.add(vertex)
            for weight, neighbor in adjacent[vertex]:
                heapq.heappush(queue, (distance + weight, neighbor))
    raise Review("disconnected_graph")


def truth_value(expression: str, values_by_variable: dict, replace_implication: bool) -> bool:
    """Evaluate the four connective forms present in the worksheet."""
    tree = expression.replace(" ", "")
    for operation in "→∨∧":
        depth = 0
        for i, symbol in enumerate(tree):
            depth += (symbol == "(") - (symbol == ")")
            if depth == 0 and symbol == operation:
                left = truth_value(tree[:i], values_by_variable, replace_implication)
                right = truth_value(tree[i + 1:], values_by_variable, replace_implication)
                if operation == "→":
                    return (left and right) if replace_implication else (not left or right)
                return (left and right) if operation == "∧" else (left or right)
    if tree.startswith("(") and tree.endswith(")"):
        return truth_value(tree[1:-1], values_by_variable, replace_implication)
    if tree.startswith("¬"):
        return not truth_value(tree[1:], values_by_variable, replace_implication)
    return values_by_variable[tree]


def informatics_task(topic: str, task: str, language: str) -> Calculation:
    match topic:
        case "двоичный поиск":
            n, = map(int, values(task))
            return Calculation(n.bit_length(), alternative=(n + 1) // 2)
        case "дополнительный код":
            value, width = map(int, values(task))
            if not -(1 << (width - 1)) <= value < 0:
                raise Review("unrecognized_task_form")
            bits = format((1 << width) + value, f"0{width}b")
            return Calculation(bits, alternative=format((1 << width) + value - 1, f"0{width}b"))
        case "информационный объём сообщения":
            alphabet, length = map(int, values(task))
            depth = (alphabet - 1).bit_length()
            return Calculation((length * depth + 7) // 8, alternative=(length * (alphabet.bit_length() - 1) + 7) // 8)
        case "кратчайший путь в графе":
            return graph_distances(task)
        case "маска подсети":
            cidr = re.search(r"(?:[0-9]+\.){3}[0-9]+/([0-9]+)", task)
            if cidr:
                prefix = int(cidr[1])
            else:
                masks = re.findall(r"\b255(?:\.[0-9]+){3}\b", task)
                mask, = masks
                prefix = ipaddress.IPv4Network("0.0.0.0/" + mask).prefixlen
            if prefix >= 31:
                raise Review("ambiguous_subnet_policy")
            available = 2 ** (32 - prefix)
            return Calculation(available - 2, alternative=available)
        case "объём растрового изображения":
            width, height, colors = map(int, values(task))
            bits = (colors - 1).bit_length() * width * height
            return Calculation(Fraction(bits, 8192), 2, Fraction(bits, 1024))
        case "перевод из шестнадцатеричной системы":
            digits = match(r"([0-9A-F]+)₁₆", task)[1]
            wrong = sum(int(digit, 16) * 10**i for i, digit in enumerate(reversed(digits)))
            return Calculation(int(digits, 16), alternative=wrong)
        case "подсчёт числа операций в циклах":
            n = int(match(r"n\s*=\s*([0-9]+)", task)[1])
            if "range(i, n)" in task:
                return Calculation(n * (n + 1) // 2, alternative=n * n, error="triangular_loop")
            if "range(i)" in task:
                return Calculation(n * (n - 1) // 2, alternative=n * n, error="triangular_loop")
            if "*= 2" in task and ("while j < n" in task or "while i < n" in task):
                nested = "for i in range(n)" in task
                factor = n if nested else 1
                return Calculation(factor * (n - 1).bit_length(), alternative=n * n if nested else n // 2,
                                   error="log_loop")
            raise Review("unrecognized_task_form")
        case "таблица истинности с импликацией":
            expression = match(r"[A-D()¬][A-D() ¬→∧∨]+", task)[0].strip()
            variables = sorted(set(re.findall(r"[A-D]", expression)))
            counts = [0, 0]
            for assignment in itertools.product((False, True), repeat=len(variables)):
                given = dict(zip(variables, assignment, strict=True))
                counts[0] += truth_value(expression, given, False)
                counts[1] += truth_value(expression, given, True)
            return Calculation(counts[0], alternative=counts[1])
        case "число обменов в сортировке пузырьком":
            items = list(map(int, match(r"\[([0-9, ]+)\]", task)[1].split(",")))
            return Calculation(sum(left > right for left, right in itertools.combinations(items, 2)),
                               alternative=math.comb(len(items), 2))
        case "число рекурсивных вызовов":
            base, threshold, step, argument = match(r"return (1|n) if n < ([0-9]+) else F\(n-1\) \+ F\(n-([0-9]+)\).*F\(([0-9]+)\)", task).groups()
            n, threshold, step = int(argument), int(threshold), int(step)
            counts = [1 for _ in range(threshold)]
            results = list(range(threshold)) if base == "n" else counts.copy()
            for i in range(threshold, n + 1):
                counts.append(1 + counts[i - 1] + counts[i - step])
                results.append(results[i - 1] + results[i - step])
            return Calculation(counts[n], alternative=results[n])
    raise Review("unsupported_topic")


def atom_counts(formula: str) -> dict[str, int]:
    text = formula.translate(SUBSCRIPT)
    tokens = re.findall(r"[A-Z][a-z]?|[0-9]+|[()]", text)
    if not tokens or "".join(tokens) != text:
        raise Review("unrecognized_formula")
    groups = [{}]
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "(":
            groups.append({})
            i += 1
            continue
        if token == ")" and len(groups) > 1:
            counts = groups.pop()
        elif token in MASSES:
            counts = {token: 1}
        else:
            raise Review("unrecognized_formula")
        i += 1
        multiplier = 1
        if i < len(tokens) and tokens[i].isdigit():
            multiplier = int(tokens[i])
            i += 1
        for element, count in counts.items():
            groups[-1][element] = groups[-1].get(element, 0) + count * multiplier
    if len(groups) != 1:
        raise Review("unrecognized_formula")
    return groups[0]


def molar_mass(formula: str) -> float:
    return sum(MASSES[element] * n for element, n in atom_counts(formula).items())


def chemistry_task(topic: str, task: str, language: str) -> Calculation:
    match topic:
        case "pH сильной кислоты":
            concentration, *dilutions = values(task)
            dilution = dilutions[0] if dilutions else 1
            protons = 2 if "H₂SO₄" in task else 1
            error = "ph_diprotic" if protons == 2 else "ph_dilution"
            wrong = concentration / dilution if protons == 2 else concentration
            return Calculation(-math.log10(protons * concentration / dilution), 2, -math.log10(wrong), error)
        case "pH слабой кислоты":
            concentration, base, ten = values(task)
            if ten != 10:
                raise Review("unrecognized_task_form")
            exponent = int(match(r"10([⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹]+)", task)[1].translate(SUPERSCRIPT))
            constant = base * 10**exponent
            return Calculation(-math.log10(math.sqrt(constant * concentration)), 2, -math.log10(concentration))
        case "закон Гесса":
            carbon, water, fuel, mass = values(task)
            formula = match(r";\s*(C[A-Za-z₀-₉]+)\s+-?[0-9]", task)[1]
            counts = atom_counts(formula)
            amount = mass / molar_mass(formula)
            return Calculation(-amount * (counts["C"] * carbon + counts["H"] / 2 * water - fuel), 0,
                               -amount * (carbon + water - fuel))
        case "законы Фарадея":
            metal = next((v for words, v in ((r"алюмини|алюминий", "Al"), (r"желез|темір", "Fe"),
                                            (r"цинк|мырыш", "Zn"), (r"меди|мыс", "Cu"),
                                            (r"никел|никель", "Ni")) if re.search(words, task.casefold())), None)
            if metal is None:
                raise Review("unrecognized_task_form")
            if metal == "Cu":
                raise Review("unspecified_copper_oxidation_state")
            charge = 3 if metal in {"Al", "Fe"} else 2
            amps, = unit_values(task, "А")
            minutes, = unit_values(task, "мин")
            constant = number(match(rf"F\s*=\s*({NUMBER})", task)[1])
            undivided = amps * minutes * 60 * MASSES[metal] / constant
            return Calculation(undivided / charge, 2, undivided)
        case "кинетика первого порядка":
            k, initial, time = values(task)
            return Calculation(initial * math.exp(-k * time), 3, initial * (1 - k * time))
        case "количество вещества и число частиц":
            mass, = unit_values(task, "г")
            multiplier = number(match(r"([0-9]+[,.][0-9]+)\s*·10²³", task)[1])
            formula = match(r"\(((?:[A-Z][a-z]?[₀-₉]*|\([A-Z][A-Za-z₀-₉]+\)[₀-₉]+)+)\)", task)[1]
            molar = molar_mass(formula)
            return Calculation(mass / molar * multiplier, 2, molar / mass * multiplier)
        case "константа равновесия":
            concentrations = re.findall(rf"\[([A-Za-z₀-₉]+)\]\s*=\s*({NUMBER})", task)
            if len(concentrations) < 2:
                raise Review("unrecognized_task_form")
            equation = task[:task.index("[")]
            reactants, products = equation.split("⇌")
            right, left, wrong_right, wrong_left = 1, 1, 1, 1
            for formula, concentration in concentrations:
                value = number(concentration)
                pattern = rf"(?<![A-Za-z0-9₀-₉])([0-9]*){re.escape(formula)}(?![A-Za-z0-9₀-₉])"
                in_products = re.search(pattern, products)
                if in_products:
                    right *= value ** int(in_products[1] or 1)
                    wrong_right *= value
                else:
                    left *= value ** int(match(pattern, reactants)[1] or 1)
                    wrong_left *= value
            return Calculation(right / left, 2, wrong_right / wrong_left)
        case "массовая доля элемента":
            molar, = values(task)
            tokens = re.findall(r"(?<![A-Za-z₀-₉])(?:[A-Z][a-z]?[₀-₉]*|\([A-Z][A-Za-z₀-₉]+\)[₀-₉]+)+", task)
            formulas = [token for token in tokens if len(token) > 1 and token not in MASSES]
            elements = [token for token in tokens if token in MASSES]
            formula, = formulas
            element, = elements
            return Calculation(100 * atom_counts(formula)[element] * MASSES[element] / molar, 1,
                               100 * MASSES[element] / molar)
        case "объём газа при нестандартных условиях":
            amount, = unit_values(task, "моль")
            temp, = unit_values(task, "°[CС]")
            pressure, = unit_values(task, "кПа")
            constant = number(match(rf"R\s*=\s*({NUMBER})", task)[1])
            return Calculation(amount * constant * (temp + 273) / pressure, 1, amount * number("22,4"))
        case "разбавление растворов":
            volume, = unit_values(task, "мл")
            initial, final = unit_values(task, "моль/л")
            total = volume * initial / final
            return Calculation(total - volume, 1, total)
        case "расчёт по недостатку":
            equation = match(r"([0-9A-Za-z₀-₉ +]+→[0-9A-Za-z₀-₉ +]+)", task)[1]
            reactants, products = equation.split("→")
            reagents = re.findall(r"([0-9]*)\s*([A-Z][A-Za-z₀-₉]*)", reactants)
            product = match(r"\(([A-Z][A-Za-z₀-₉]*)\)", task)[1]
            coef = int(match(rf"([0-9]*){re.escape(product)}(?![A-Za-z₀-₉])", products)[1] or 1)
            masses = unit_values(task, "г")
            extents = [mass / (molar_mass(formula) * int(coefficient or 1))
                       for (coefficient, formula), mass in zip(reagents, masses, strict=True)]
            return Calculation(min(extents) * coef * molar_mass(product), 1, max(extents) * coef * molar_mass(product))
    raise Review("unsupported_topic")


SOLVERS = {"math": math_task, "physics": physics_task, "informatics": informatics_task, "chemistry": chemistry_task}


def source_reasons(row: dict) -> list[str]:
    try:
        calculation = SOLVERS[row["subject"]](row["topic"], row["task"].replace("−", "-"), row["language"])
    except Review as exc:
        return [str(exc)]
    except (ArithmeticError, KeyError, ValueError, IndexError):
        return ["unrecognized_task_form"]
    reasons = []
    if not agrees(row["correct_answer"], calculation.result, calculation.decimals):
        reasons.append("answer_disagrees_with_recalculation")
    if row["is_correct"] == "false":
        if calculation.error and row["error_type"] != calculation.error:
            reasons.append("diagnosis_code_conflicts_with_task")
        if calculation.alternative is not None and not agrees(row["student_answer"], calculation.alternative, calculation.decimals):
            reasons.append("diagnosis_not_supported_by_recalculation")
    elif not same_answer(row["student_answer"], row["correct_answer"]):
        reasons.append("correct_mark_conflicts_with_answers")
    return reasons
