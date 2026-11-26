"""Метрики и разметка золотого набора."""
import unittest

from search.build_gold import resolve
from search.bm25 import RankingConfig
from search.evaluate import GoldenQuery, grades, ndcg
from search.tests.fixtures import categories_frame, engine, products_frame


class NdcgTest(unittest.TestCase):
    def test_perfect_ranking_is_one(self):
        self.assertAlmostEqual(ndcg([3, 3, 1, 0], 4, n_targets=2, n_related=1), 1.0)

    def test_order_matters(self):
        good = ndcg([3, 0, 1], 3, n_targets=1, n_related=1)
        bad = ndcg([0, 1, 3], 3, n_targets=1, n_related=1)
        self.assertGreater(good, bad)

    def test_no_relevance_is_zero(self):
        self.assertEqual(ndcg([0, 0, 0], 3, n_targets=1, n_related=0), 0.0)

    def test_never_exceeds_one_without_collapse(self):
        """Без свёртки в выдаче бывает несколько товаров одной группы — идеал должен это учитывать."""
        self.assertLessEqual(ndcg([3, 3, 3], 3, n_targets=1, n_related=0, collapsed=False), 1.0)


class GradesTest(unittest.TestCase):
    def setUp(self):
        self.engine = engine()
        self.key = self.engine.group_key
        self.price = self.engine.price

    def query(self, targets, related=frozenset(), max_price=0.0):
        return GoldenQuery("q", "точный", "dev", "llm", frozenset(targets), frozenset(related), max_price)

    def test_marks_by_group(self):
        result = self.engine.search("kaspersky", 3, RankingConfig(use_synonyms=False))
        query = self.query([100], [200])
        marks = grades(result, query, self.key, self.price)
        self.assertEqual(marks[0], 3)

    def test_price_limit_applies_to_price_not_relevance(self):
        result = self.engine.search("монитор", 1, RankingConfig(use_synonyms=False))
        query = self.query([400], max_price=10000)   # монитор стоит 18990
        self.assertEqual(grades(result, query, self.key, self.price), [0])
        query = self.query([400], max_price=20000)
        self.assertEqual(grades(result, query, self.key, self.price), [3])


class ResolveTest(unittest.TestCase):
    def setUp(self):
        self.products, self.categories = products_frame(), categories_frame()

    def test_group_rule(self):
        mask = resolve("g100", self.products, self.categories)
        self.assertEqual(int(mask.sum()), 2)

    def test_category_rule_includes_children(self):
        """c652 — корень: в правило попадают и «Антивирусы для организаций», и «для дома»."""
        mask = resolve("c652", self.products, self.categories)
        self.assertEqual(int(mask.sum()), 3)

    def test_and_or_negation(self):
        self.assertEqual(int(resolve("c652 & v/Доктор Веб/", self.products, self.categories).sum()), 1)
        self.assertEqual(int(resolve("c650 | c3775", self.products, self.categories).sum()), 3)
        self.assertEqual(int(resolve("c80842 & !n/[Мм]онитор/", self.products, self.categories).sum()), 1)


if __name__ == "__main__":
    unittest.main()
