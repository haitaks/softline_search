"""Этап 6. Предложения: уточнение запроса, категории и комплементарные товары.

    SuggestService.spell(query)     — «возможно, вы имели в виду»: опечатка, раскладка, слипшееся слово
    SuggestService.categories(query) — категория запроса и её подкатегории для уточнения
    SuggestService.related(query)    — товары из комплементарных категорий («с ноутбуком берут сумку»)

Граф комплементарности — data/complements.csv: пары «категория -> категория». Он заполнен по
дереву каталога: у ноутбука это сумки, док-станции, блоки питания, мониторы и ИБП.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .text import switch_layout, to_cyrillic, to_latin, typo_limit


@dataclass
class Suggestion:
    corrected: str = None                 # исправленный запрос, если он отличается
    categories: list = field(default_factory=list)   # [{id, name, path, count}]
    related: pd.DataFrame = None          # товары комплементарных категорий


class SuggestService:
    def __init__(self, engine, complements_path=None):
        self.engine = engine
        self.products = engine.products
        self.complements = self._load_complements(complements_path)
        self._category_catalog = None

    # --- категории ------------------------------------------------------------------------
    def category_catalog(self):
        """id -> (имя, путь) по всем категориям каталога; берётся из продуктов и их путей."""
        if self._category_catalog is None:
            catalog = {}
            for category_id, path in zip(self.products["category_id"], self.products["category_path"]):
                name = str(path).split(" > ")[-1] if path else str(category_id)
                catalog.setdefault(int(category_id), (name, str(path)))
            self._category_catalog = catalog
        return self._category_catalog

    def _load_complements(self, path):
        path = Path(path) if path else config.COMPLEMENTS
        pairs = {}
        if path.exists():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.split("#")[0].strip()
                if line:
                    source, target = (int(value) for value in line.split(",")[:2])
                    pairs.setdefault(source, []).append(target)
        return pairs

    def complementary_categories(self, category, limit=3):
        """Комплементарные категории для найденной категории запроса.

        Сначала ищем категорию в графе напрямую, затем среди её предков (если нашли подкатегорию
        ноутбуков, пригодятся цели ноутбуков в целом)."""
        catalog = self.category_catalog()
        node, targets, seen = category["id"], [], set()
        parent = getattr(self.engine, "category_parent", {})
        while node is not None and node not in seen and len(targets) < limit:
            seen.add(node)
            for target in self.complements.get(node, ()):
                if target not in targets and target in catalog:
                    targets.append(target)
            node = parent.get(node)
        return [{"id": target, "name": catalog[target][0], "path": catalog[target][1]} for target in targets[:limit]]

    def categories(self, query, k=5):
        """Категория запроса и её подкатегории с количеством доступных товаров."""
        result = self.engine.search(query, 10)
        category = result.category
        if not category:
            return []
        catalog = self.category_catalog()
        levels = self.engine.category_levels
        inside = self.engine.docs_in_category(category["id"])
        suggestions = []
        pool_empty = np.array([], dtype=np.int64)
        if category["level"] < 3:   # найдена не-листовая категория: уточняем её подкатегориями
            pool = levels[category["level"]][inside]
        else:                       # лист: предлагаем соседние категории того же родителя
            parent = self.engine.category_parent.get(category["id"])
            pool = levels[2][self.engine.docs_in_category(parent)] if parent else pool_empty
        counts = pd.Series(pool).value_counts()
        for category_id, count in counts.items():
            if int(category_id) == category["id"]:
                continue
            name, path = catalog.get(int(category_id), (str(category_id), ""))
            suggestions.append({"id": int(category_id), "name": name, "path": path, "count": int(count)})
            if len(suggestions) >= k:
                break
        if not suggestions:   # уточнять нечем: показываем саму категорию
            suggestions.append({"id": category["id"], "name": catalog.get(category["id"], ("", ""))[0],
                                "path": category["path"], "count": int(inside.sum())})
        return suggestions[:k]

    def related(self, query, k=5):
        """Товары комплементарных категорий: доступные, с ценой, по одному на группу."""
        result = self.engine.search(query, 10)
        if not result.category:
            return pd.DataFrame()
        targets = self.complementary_categories(result.category)
        if not targets:
            return pd.DataFrame()
        products = self.engine.products
        on_sale = products["available"].to_numpy() & (products["price"].to_numpy() > 0)
        chosen = []
        for target in targets:      # по порядку из графа: сначала самые близкие категории
            mask = (products["category_id"] == target["id"]).to_numpy() & on_sale
            candidates = products[mask].copy()
            if candidates.empty:
                continue
            candidates["group"] = candidates["group_id"].fillna(-candidates["id"])
            # по одному товару группы; у кого больше вариантов — тот и ходовой
            candidates["variants"] = candidates.groupby("group")["id"].transform("size")
            candidates = candidates.sort_values(["variants", "price"], ascending=[False, True])
            chosen.extend(candidates.drop_duplicates("group").head(2).to_dict("records"))
            if len(chosen) >= k:
                break
        if not chosen:
            return pd.DataFrame()
        return pd.DataFrame(chosen[:k])[["id", "name", "vendor", "price", "url", "category_path", "available", "group_id"]]

    # --- «возможно, вы имели в виду» --------------------------------------------------------
    def spell(self, query):
        """Исправленный запрос, если словарь каталога знает его лучше, чем исходный.

        Сначала пробуем переключить раскладку всех слов, затем исправить по одному слову:
        опечатка, транслит, слипшееся написание."""
        from .text import clean_text

        vocab, tokenizer = self.engine.vocabulary, self.engine.tokenizer
        text = clean_text(query)
        switched = switch_layout(text)
        if switched and self.support(switched) > self.support(text) + 0.5:
            return switched

        changed = False
        words = []
        for raw in tokenizer.words(text):
            forms = raw[1]
            if any(vocab.freq(term) for term in tokenizer.tokenize(raw[0])) or not forms:
                words.append(raw[0])
                continue
            form = forms[0]
            candidates = []
            if len(form) >= 4:
                candidates += [term for term, _ in vocab.similar(form, typo_limit(form)) if term != form]
            if len(form) >= 5:   # бренд другим алфавитом: «касперски» <-> «kaspersky»
                variants = to_cyrillic(form) if form[0].isascii() else to_latin(form)
                for variant in variants:
                    candidates += [term for term, _ in vocab.similar(variant, 1 if len(variant) >= 8 else 0)]
            if candidates:
                replacement = _same_script(form, candidates[0])
                words.append(replacement)
                changed = True
            else:
                words.append(raw[0])
        return " ".join(words) if changed else None

    def support(self, text):
        """Сколько слов текста знает каталог."""
        from .text import clean_text

        vocab = self.engine.vocabulary
        forms = self.engine.tokenizer.forms(clean_text(text))
        return sum(1 for form in set(forms) if len(form) >= 2 and vocab.freq(form))


def _same_script(original, candidate):
    """Переводит кандидата в алфавит исходного слова, чтобы правка не меняла раскладку."""
    if not original:
        return candidate
    cyr = original[0].lower() in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    is_cyr = candidate[0].lower() in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    if cyr == is_cyr:
        return candidate
    return to_cyrillic(candidate) if cyr else to_latin(candidate)


def suggest(engine, query, k=5):
    """Короткая обёртка для API и CLI."""
    service = SuggestService(engine)
    return Suggestion(corrected=service.spell(query), categories=service.categories(query, k),
                      related=service.related(query, k))
