"""Нормализация, токенизация и расширение запроса."""
import unittest

from search.text import (Alternative, QueryExpander, Synonyms, Tokenizer, TokenizerConfig, Vocabulary,
                         edit_distance, parse_price_constraint, split_alnum, switch_layout, to_cyrillic,
                         to_latin, typo_limit, unify_script)


class TokenizerTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()

    def test_script_glitches(self):
        """Случайные чужие буквы заменяются на похожие свои: так в фиде испорчены названия."""
        self.assertEqual(unify_script("Комп" + chr(97) + "с"), ("Компас",))
        self.assertEqual(unify_script(chr(1057) + "ontent"), ("Content",))
        self.assertEqual(unify_script("Битрик" + chr(99)), ("Битрикс",))

    def test_glued_words_are_cut(self):
        self.assertEqual(unify_script("УправлениеVLAN"), ("Управление", "VLAN"))
        self.assertEqual(unify_script("ipподдержка"), ("ip", "поддержка"))

    def test_camel_case(self):
        self.assertEqual(self.tokenizer.forms("КриптоПро CSP"), ["криптопро", "крипто", "про", "csp"])
        self.assertEqual(self.tokenizer.forms("MaxPatrol"), ["maxpatrol", "max", "patrol"])

    def test_compound_article_kept_whole_and_in_parts(self):
        self.assertEqual(self.tokenizer.forms("RTX-4070"), ["rtx-4070", "rtx", "4070"])
        self.assertEqual(self.tokenizer.forms("C++"), ["c++"])  # пустые части не превращаются в слова

    def test_lemma_added_not_replaced(self):
        """pymorphy ошибается на брендах, поэтому исходная форма остаётся в индексе."""
        terms = self.tokenizer.tokenize("лицензии Касперского")
        self.assertIn("лицензии", terms)
        self.assertIn("лицензия", terms)

    def test_stop_words(self):
        self.assertEqual(self.tokenizer.tokenize("купить офис"), ["офис"])
        self.assertEqual(self.tokenizer.tokenize("windows 11 про"), ["windows", "11"])

    def test_naive_config_is_plain_word_split(self):
        naive = Tokenizer(TokenizerConfig.naive())
        self.assertEqual(naive.tokenize("RTX-4070 для дома"), ["rtx", "4070", "для", "дома"])

    def test_split_alnum(self):
        self.assertEqual(split_alnum("rtx4070"), ["rtx", "4070"])
        self.assertEqual(split_alnum("4070"), ["4070"])


class LayoutTranslitTest(unittest.TestCase):
    def test_switch_layout(self):
        self.assertEqual(switch_layout("фтнвуыл"), "anydesk")
        self.assertEqual(switch_layout("vjybnjh"), "монитор")
        self.assertIsNone(switch_layout("мтс-webinar"))  # смешанный алфавит не переключаем

    def test_transliterate(self):
        self.assertIn("kasperskiy", to_latin("касперский"))  # «kaspersky» находится за одну правку
        self.assertIn("mdaemon", to_latin("мдаемон"))
        self.assertIn("криптопро", to_cyrillic("cryptopro"))

    def test_edit_distance(self):
        self.assertEqual(edit_distance("kasperskiy", "kaspersky", 2), 1)
        self.assertEqual(edit_distance("kasprskey", "kaspersky", 2), 2)
        self.assertEqual(edit_distance("abc", "acb", 1), 1)          # перестановка соседних букв
        self.assertEqual(edit_distance("abc", "xyz", 1), 2)          # больше лимита -> лимит + 1
        self.assertEqual(typo_limit("винт"), 1)
        self.assertEqual(typo_limit("резервное"), 2)  # девять букв — допускаем две правки
        self.assertEqual(typo_limit("бесперебойного"), 2)


class PriceTest(unittest.TestCase):
    def test_constraint(self):
        self.assertEqual(parse_price_constraint("ноутбук до 50000 руб"), ("ноутбук", 50000))
        self.assertEqual(parse_price_constraint("монитор до 15 тыс"), ("монитор", 15000))
        self.assertEqual(parse_price_constraint("мышь до 1000"), ("мышь", 1000))

    def test_quantity_is_not_price(self):
        text, price = parse_price_constraint("windows server до 5 пользователей")
        self.assertIsNone(price)
        self.assertIn("5 пользователей", text)


class VocabularyTest(unittest.TestCase):
    def setUp(self):
        terms = ["kaspersky", "касперский", "касперски", "photoshop", "photocopy", "офис", "office",
                 "виндовс", "копирование", "кодирование", "linuks", "linux"]
        self.vocab = Vocabulary(terms, [50, 40, 5, 166, 6, 200, 300, 10, 4157, 52, 3, 30], n_docs=1000)

    def test_similar_returns_distance_not_frequency(self):
        """Возвращается расстояние правки, иначе ближайший кандидат выбирался бы по редкости."""
        found = dict(self.vocab.similar("photosop", 2))
        self.assertEqual(found["photoshop"], 1)
        self.assertEqual(found["photocopy"], 2)

    def test_idf(self):
        self.assertGreater(self.vocab.idf("photoshop"), self.vocab.idf("office"))


class ExpanderTest(unittest.TestCase):
    def setUp(self):
        terms = ["kaspersky", "касперский", "касперски", "photoshop", "photocopy", "офис", "office",
                 "виндовс", "windows", "копирование", "кодирование", "криптопро", "крипто", "csp",
                 "битрикс", "битрикс24", "24", "secret", "net", "anydesk", "мдаемон", "mdaemon", "антивирус", "антивирь"]
        df = [50, 40, 5, 166, 6, 200, 300, 10, 400, 4157, 52, 60, 3, 9, 20, 5, 300, 800, 12, 10, 11, 8, 900, 5]
        self.vocab = Vocabulary(terms, df, n_docs=1000)
        self.tokenizer = Tokenizer()
        synonyms = Synonyms()
        synonyms.add(["виндовс", "windows"], self.tokenizer, symmetric=False)  # жаргон -> каноническое
        synonyms.add(["мдаемон", "mdaemon"], self.tokenizer)
        synonyms.add(["антивирь", "антивирус"], self.tokenizer, symmetric=False)
        self.expander = QueryExpander(self.vocab, self.tokenizer, synonyms)

    def kinds(self, query):
        return {alt.kind: alt for alt in self.expander.expand(query)}

    def test_typo_prefers_nearest(self):
        self.assertEqual(self.kinds("adobe photosop")["typo"].terms, ("photoshop",))

    def test_layout_of_single_word(self):
        expanded = self.expander.expand("фтнвуыл")
        self.assertIn(("anydesk",), [alt.terms for alt in expanded])

    def test_glued_word_is_split(self):
        terms = {term for alt in self.expander.expand("secretnet") for term in alt.terms}
        self.assertTrue({"secret", "net"} <= terms)

    def test_synonym_is_one_way(self):
        """Жаргон раскрывается в каноническое слово, но обратной связи нет."""
        self.assertIn(("антивирус",), [alt.terms for alt in self.expander.expand("антивирь")])
        self.assertNotIn(("антивирь",), [alt.terms for alt in self.expander.expand("антивирус")])

    def test_merge_only_between_separate_words(self):
        """«5.0» не должно превращаться в «50»: это части одного токена."""
        expanded = self.expander.expand("csp 5.0")
        self.assertNotIn(("50",), [alt.terms for alt in expanded])

    def test_expansion_of_known_word_is_weighted_down_and_capped(self):
        alt = self.kinds("виндовс")["synonym"]
        self.assertLess(alt.weight, 1.0)
        self.assertAlmostEqual(alt.cap, self.vocab.idf("виндовс"))


class AlternativeTest(unittest.TestCase):
    def test_counts_default(self):
        self.assertTrue(Alternative(("a",), 1.0, "term").counts)
        self.assertFalse(Alternative(("a",), 1.0, "merge", counts=False).counts)


if __name__ == "__main__":
    unittest.main()
