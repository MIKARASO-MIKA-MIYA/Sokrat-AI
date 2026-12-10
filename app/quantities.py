import re
from fractions import Fraction


UNITS = {
    "мм": ("length", Fraction(1, 1000)), "см": ("length", Fraction(1, 100)),
    "м": ("length", 1), "км": ("length", 1000),
    "мг": ("mass", Fraction(1, 1000)), "г": ("mass", 1), "кг": ("mass", 1000),
    "мл": ("volume", Fraction(1, 1000)), "л": ("volume", 1),
    "см³": ("volume", Fraction(1, 1000)), "м³": ("volume", 1000),
    "с": ("time", 1), "мин": ("time", 60), "ч": ("time", 3600), "сағ": ("time", 3600),
    "па": ("pressure", 1), "кпа": ("pressure", 1000),
    "дж": ("energy", 1), "кдж": ("energy", 1000),
    "бит": ("data", 1), "байт": ("data", 8),
    "kib": ("data", 8 * 2**10), "mib": ("data", 8 * 2**20),
    "kbit": ("data", 10**3), "mbit": ("data", 10**6),
}
NUMBER = r"[+−-]?\d+(?:[.,]\d+)?"
UNIT = "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True))
EQUALITY = re.compile(rf"(?<![\w.,+−*/^×·−-])({NUMBER})\s*({UNIT})\s*=\s*"
                      rf"({NUMBER})\s*({UNIT})(?![\w/³²])", re.I)
LEFT_FACTOR = re.compile(r"[*×·/^÷−+-]\s*$")
RIGHT_FACTOR = re.compile(r"^\s*[*×·/^÷−+-]")


def inconsistent_conversion(text: str) -> bool:
    for match in EQUALITY.finditer(text):
        if LEFT_FACTOR.search(text[:match.start()]) or RIGHT_FACTOR.match(text[match.end():]):
            continue
        number_left, unit_left, number_right, unit_right = match.groups()
        dimension_left, scale_left = UNITS[unit_left.lower()]
        dimension_right, scale_right = UNITS[unit_right.lower()]
        if dimension_left != dimension_right:
            return True
        left = Fraction(number_left.replace(",", ".").replace("−", "-")) * scale_left
        right = Fraction(number_right.replace(",", ".").replace("−", "-")) * scale_right
        if left != right:
            return True
    return False
