"""Проверка формул BM25 на маленьких корпусах против независимых ориентиров."""
import unittest

import numpy as np
import scipy.sparse as sp

from search.bm25 import FieldIndex, MultiFieldBM25
from search.text import Alternative


def field_index(docs_tokens, n_terms, idf_variant="lucene"):
    """FieldIndex из списков термов (с повторами)."""
    indices, counts, indptr, doc_len = [], [], [0], []
    for tokens in docs_tokens:
        for term, count in __import__("collections").Counter(tokens).items():
            indices.append(term)
            counts.append(count)
        indptr.append(len(indices))
        doc_len.append(len(tokens))
    tf = sp.csr_matrix((np.asarray(counts, dtype=np.float32), np.asarray(indices, dtype=np.int32),
                        np.asarray(indptr, dtype=np.int64)), shape=(len(docs_tokens), n_terms))
    return FieldIndex(tf, np.asarray(doc_len, dtype=np.float64), idf_variant)


class MultiFieldBM25Test(unittest.TestCase):
    def setUp(self):
        # 6 документов, 5 термов; df не превосходит половины корпуса, поэтому classic idf всюду > 0
        self.docs = [[0, 1], [0, 2, 2], [1, 3], [0, 4, 4, 4], [2, 3], [1, 1, 4]]

    def test_sum_matches_rank_bm25(self):
        """Один поле в режиме sum — это учебный Okapi BM25, как в библиотеке rank_bm25."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:  # библиотека нужна только для этой сверки
            self.skipTest("rank_bm25 не установлен")
        index = field_index(self.docs, 5, "classic")
        engine = MultiFieldBM25({"f": index}, {"f": 1.0}, "classic", "sum")
        for k1, b in ((1.5, 0.75), (1.2, 0.5), (2.0, 0.0)):
            reference = BM25Okapi(self.docs, k1=k1, b=b)
            for term in range(5):
                expected = reference.get_scores([term])
                got = engine.score([Alternative((str(term),), 1.0, "term")], {str(term): term}, k1, b)
                np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5, err_msg=f"k1={k1} b={b} term={term}")

    def test_combined_matches_bruteforce(self):
        """BM25F сходится с прямым вычислением формулы на плотных массивах."""
        fields = {"name": [[0, 1], [0], [1], [0, 2], [], [2]],
                  "desc": [[1], [0, 0], [2, 2], [], [1, 2], [0, 1, 2]]}
        weights = {"name": 3.0, "desc": 0.5}
        k1, b = 1.5, 0.75
        indexes = {field: field_index(docs, 3, "lucene") for field, docs in fields.items()}
        global_df = np.asarray([4, 5, 4])           # терм есть хотя бы в одном поле документа
        engine = MultiFieldBM25(indexes, weights, "lucene", "combined", global_df)

        n = 6
        idf = np.log(1 + (n - global_df + 0.5) / (global_df + 0.5))
        expected = np.zeros(n)
        for doc in range(n):
            for term in (0, 2):                     # запрос из двух термов
                weighted_tf = 0.0
                for field, docs in fields.items():
                    tf = docs[doc].count(term)
                    norm = (1 - b) + b * len(docs[doc]) / (sum(len(d) for d in docs) / n)
                    weighted_tf += weights[field] * tf / norm
                expected[doc] += idf[term] * (k1 + 1) * weighted_tf / (k1 + weighted_tf)
        alternatives = [Alternative(("0",), 1.0, "term"), Alternative(("2",), 1.0, "term")]
        got = engine.score(alternatives, {"0": 0, "2": 2}, k1, b)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)

    def test_phrase_needs_all_terms(self):
        """Фраза из двух термов засчитывается только документам со всеми словами."""
        index = field_index([[0, 1], [0], [1], [0, 1, 1]], 2, "lucene")
        engine = MultiFieldBM25({"f": index}, {"f": 1.0}, "lucene", "combined")
        phrase = Alternative(("0", "1"), 1.0, "synonym")
        got = engine.score([phrase], {"0": 0, "1": 1}, 1.5, 0.75)
        self.assertGreater(got[0], 0)
        self.assertEqual(got[1], 0)
        self.assertEqual(got[2], 0)
        self.assertGreater(got[3], 0, "документ с обоими словами засчитывается")
        single = engine.score([Alternative(("1",), 1.0, "term")], {"0": 0, "1": 1}, 1.5, 0.75)
        np.testing.assert_allclose(got[3], min(got[3], single[3]))  # не больше оценки любого из слов

    def test_two_distinct_terms_beat_one_repeated(self):
        """Главное свойство BM25F: совпадение по двум словам запроса важнее одного слова во многих полях.

        Документ A — длинное название с обоими словами. Документ B — слово 1 дважды в коротком
        названии плюс в производителе и в категории (так в каталоге выглядит «Linux Center Linux …»)."""
        docs = {"title": [[0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], [1, 1], [3], [4, 4, 4, 4]],
                "vendor": [[5], [1], [6], [7]],
                "cat": [[8], [1], [9], [10]]}
        indexes = {field: field_index(tokens, 11, "lucene") for field, tokens in docs.items()}
        weights = {"title": 3.0, "vendor": 2.0, "cat": 1.0}
        query = [Alternative(("0",), 1.0, "term"), Alternative(("1",), 1.0, "term")]
        ids = {"0": 0, "1": 1}
        global_df = np.asarray([1, 1] + [1] * 9)      # термы 0 и 1 только в названиях A и B

        summed = MultiFieldBM25(indexes, weights, "lucene", "sum", global_df)
        combined = MultiFieldBM25(indexes, weights, "lucene", "combined", global_df)
        self.assertEqual(np.argmax(summed.score(query, ids, 1.5, 0.75)), 1, "в сумме полей побеждает одно слово")
        self.assertEqual(np.argmax(combined.score(query, ids, 1.5, 0.75)), 0, "в BM25F побеждают оба слова")


if __name__ == "__main__":
    unittest.main()
