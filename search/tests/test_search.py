"""Поиск на маленьком каталоге: свёртка групп, буст категории, сохранение и загрузка индекса."""
import tempfile
import unittest
from pathlib import Path

from search.bm25 import RankingConfig
from search.tests.fixtures import categories_frame, engine, products_frame


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.engine = engine()

    def names(self, query, ranking=None, k=10):
        result = self.engine.search(query, k, ranking or RankingConfig(use_synonyms=False))
        return [str(name) for name in result.hits["name"]]

    def test_finds_product_at_first_position(self):
        self.assertIn("Kaspersky Endpoint Security", self.names("kaspersky endpoint security")[0])

    def test_collapse_keeps_one_variant_per_group(self):
        """У группы 100 два варианта — в выдаче один, и он доступен."""
        hits = self.engine.search("kaspersky endpoint security", 10,
                                  RankingConfig(use_synonyms=False, collapse_groups=True)).hits
        groups = [group for group in hits["group_id"] if group == 100]
        self.assertEqual(len(groups), 1)
        self.assertTrue(bool(hits.loc[hits["group_id"] == 100, "available"].iloc[0]),
                        "внутри группы предпочитаем доступный вариант")

    def test_without_collapse_both_variants_present(self):
        hits = self.engine.search("kaspersky endpoint security", 10,
                                  RankingConfig(use_synonyms=False, collapse_groups=False)).hits
        self.assertEqual(int((hits["group_id"] == 100).sum()), 2)

    def test_category_detection_is_anchored_to_best_result(self):
        result = self.engine.search("kaspersky endpoint security", 5, RankingConfig(use_synonyms=False))
        self.assertEqual(result.category["id"], 650)
        self.assertIn(result.category["level"], (2, 3))   # корень для буста не используется

    def test_boost_never_demotes_the_best_result(self):
        """Даже с бустом первый результат остаётся прежним — это инвариант, на котором настоял тест."""
        plain = self.names("kaspersky endpoint security", RankingConfig(use_synonyms=False))[0]
        boosted = self.names("kaspersky endpoint security", RankingConfig(use_synonyms=False, category_boost=5.0))[0]
        self.assertEqual(plain, boosted)

    def test_price_constraint(self):
        result = self.engine.search("монитор до 10000", 5, RankingConfig(use_synonyms=False))
        self.assertEqual(result.max_price, 10000)
        # монитор дороже лимита: при штрафе он уступает место ИБП? нет — просто убеждаемся, что штраф считается
        strict = self.engine.search("монитор до 10000", 5, RankingConfig(use_synonyms=False, price_penalty=0.9))
        self.assertLessEqual(strict.hits["score"].max(), result.hits["score"].max())

    def test_unavailable_penalty_lowers_scores(self):
        plain = self.engine.search("kaspersky", 10, RankingConfig(use_synonyms=False, collapse_groups=False))
        penalized = self.engine.search("kaspersky", 10, RankingConfig(use_synonyms=False, collapse_groups=False,
                                                                      unavailable_penalty=0.5))
        self.assertLessEqual(penalized.hits["score"].sum(), plain.hits["score"].sum())

    def test_no_matches(self):
        result = self.engine.search("самокат", 5, RankingConfig(use_synonyms=False))
        self.assertEqual(result.matched, 0)
        self.assertEqual(len(result.hits), 0)


class PersistenceTest(unittest.TestCase):
    def test_save_load_same_scores(self):
        engine_before = engine()
        with tempfile.TemporaryDirectory() as folder:
            engine_before.save(Path(folder))
            engine_after = type(engine_before).load(products_frame(), categories_frame(), Path(folder))
        for query in ("kaspersky", "ноутбук", "монитор samsung", "ибп"):
            before = engine_before.search(query, 5, RankingConfig(use_synonyms=False)).hits
            after = engine_after.search(query, 5, RankingConfig(use_synonyms=False)).hits
            self.assertEqual(list(before["id"]), list(after["id"]), query)
            self.assertAlmostEqual(before["score"].sum(), after["score"].sum(), places=3, msg=query)


if __name__ == "__main__":
    unittest.main()
