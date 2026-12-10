import unittest

from app.leak import names_asymptotic_answer
from app.retrieval import compatible, scope, suitable_target

class ContextValidationTests(unittest.TestCase):
    def test_distinguishes_operator_families(self):
        self.assertFalse(compatible(scope("Упрости log₂(x+5)"), scope("Упрости (x+5)²")))
        self.assertTrue(compatible(scope("log₆(x−5)"), scope("log₂(x−3)")))
        self.assertFalse(compatible(scope("Коллекция выполняет push(A) и pop()"), scope("Цикл range(1, 10)")))

    def test_distinguishes_scales_in_shared_quantities(self):
        self.assertFalse(compatible(scope("Нагрей от 20 °C до 25 °C"), scope("Нагрей от 290 К до 325 К")))
        self.assertFalse(compatible(scope("25 м³ газа при 80 кПа"), scope("25 см³ газа при 80 кПа")))
        self.assertTrue(compatible(scope("Скорость 20 км/сағ"), scope("Скорость 40 км/ч")))
        self.assertTrue(compatible(scope("Объём 0,5 л"), scope("Объём 2 л и давление 50 кПа")))

    def test_rejects_leak_and_repeated_question(self):
        row = {"task": "Вычисли сумму длин двух данных отрезков.", "correct_answer":"194", "language":"ru"}
        target = {"diagnosis":"Возможная причина расхождения: потерялась единица измерения.",
                  "hint_steps":["Согласуй единицы измерения.", "Сложи длины двух отрезков."],
                  "check_question":"Какая величина имеет размерность длины?"}
        self.assertTrue(suitable_target(row, target))
        self.assertFalse(suitable_target(row, dict(target, diagnosis="Ответ равен 194.")))
        self.assertFalse(suitable_target(row, dict(target, check_question="Вычисли сумму длин двух данных отрезков?")))


class AsymptoticDisclosureTests(unittest.TestCase):
    def test_recognizes_variable_renaming_in_multiple_asymptotic_forms(self):
        self.assertTrue(names_asymptotic_answer("Дарежесі O(k³) болып шығады.", "O(n^3)"))
        self.assertTrue(names_asymptotic_answer("Ищем O(log(m)).", "O(log k)"))
        self.assertTrue(names_asymptotic_answer("Проверь Θ(t log t).", "Θ(n log n)"))

    def test_leaves_other_orders_and_unresolved_multivariate_forms(self):
        self.assertFalse(names_asymptotic_answer("Сравни O(r²) с оценкой.", "O(n^3)"))
        self.assertFalse(names_asymptotic_answer("Сравни O(r*s) с оценкой.", "O(n²)"))
        self.assertFalse(names_asymptotic_answer("Класс Θ(r) ниже.", "O(n^3)"))
