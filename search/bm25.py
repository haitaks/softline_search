"""Этап 3. Индекс и поиск на BM25 (numpy + scipy.sparse). Этапы 5–6 — улучшения ранжирования.

Формула Okapi BM25 для терма t в документе d:

    score(t, d) = idf(t) · tf · (k1 + 1) / (k1 · (1 - b + b · len(d) / avglen) + tf)

    idf(t) = ln((N - df + 0.5) / (df + 0.5))      — классический, бывает отрицательным
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))  — тот же, но всегда неотрицательный

Всё, что не зависит от запроса (насыщение по tf, нормировка по длине, idf), считается один раз
и хранится разреженной матрицей (документы × термы). Оценка запроса — сумма столбцов с весами
термов, поэтому поиск занимает миллисекунды.

Несколько полей товара (название, производитель, категория…) взвешиваются двумя способами:

    saturation="sum"       — отдельный BM25 по каждому полю, оценки складываются с весами полей;
    saturation="combined"  — BM25F: взвешенные частоты терма сначала складываются по полям,
                             и только потом применяется насыщение. Вклад одного терма ограничен,
                             поэтому совпадение по двум словам запроса не перебивается одним
                             словом, которое случайно повторилось в четырёх полях.
"""
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .text import (QueryExpander, Synonyms, Tokenizer, TokenizerConfig, Vocabulary, clean_text,
                   parse_price_constraint)

TEXT_FIELDS = ("name", "vendor_code", "vendor", "category_path", "params_text", "description")


@dataclass(frozen=True)
class IndexConfig:
    """Что определяет построение индекса."""
    tokenizer: TokenizerConfig = TokenizerConfig()
    field_weights: dict = None      # None — одно «серое» поле search_text из всех текстов товара
    idf_variant: str = "lucene"     # lucene (неотрицательный) | classic (как в учебнике)
    saturation: str = "combined"    # combined (BM25F) | sum (сумма оценок полей)

    @property
    def fields(self):
        if self.field_weights is None:
            return ("search_text",)
        return tuple(field for field in TEXT_FIELDS if self.field_weights.get(field, 0) > 0)

    @property
    def name(self):
        layout = "single" if self.field_weights is None else "fields"
        return f"{layout}-{self.saturation}-{self.idf_variant}-{self.tokenizer.name}"


@dataclass(frozen=True)
class RankingConfig:
    """Что определяет только ранжирование — меняется без перестройки индекса."""
    k1: float = config.DEFAULT_K1
    b: float = config.DEFAULT_B
    collapse_groups: bool = True          # свёртка вариантов по group_id
    unavailable_penalty: float = 0.0      # доля штрафа товарам с available=false
    category_boost: float = 2.0           # прибавка к оценке товаров из категории запроса (сетка на dev)
    price_penalty: float = 0.2            # доля штрафа товарам дороже «до N» из запроса
    expand_layout: bool = True            # неправильная раскладка: фтнвуыл -> anydesk
    expand_translit: bool = True          # транслит брендов: касперский -> kaspersky
    expand_typos: bool = True             # опечатки в словах, которых нет в каталоге
    expand_merge: bool = True             # «крипто про» -> «криптопро»
    expansion_weight: float = 0.5         # вес синонима/транслита, когда само слово в каталоге есть
    use_synonyms: bool = True
    coordination: float = 1.0             # доля найденных слов запроса в степени (BM25F coord factor)
    category_min_share: float = 0.5       # какая доля топ-10 должна принадлежать категории, чтобы бустить
    category_mode: str = "best"           # best — категория лучшего результата | mode — мода топ-10


# Базовое ранжирование: ничего сверх «сырого» BM25 — ни свёртки, ни расширений, ни штрафов.
NAIVE_RANKING = RankingConfig(k1=1.5, b=0.75, collapse_groups=False, unavailable_penalty=0.0,
                              category_boost=0.0, price_penalty=0.0, expand_layout=False,
                              expand_translit=False, expand_typos=False, expand_merge=False,
                              use_synonyms=False, coordination=0.0)


class FieldIndex:
    """tf-матрица одного поля (документы × термы) и её запросонезависимые взвешивания."""

    def __init__(self, tf, doc_len, idf_variant="lucene"):
        self.tf = tf.tocsr()
        self.doc_len = np.asarray(doc_len, dtype=np.float64)
        self.n_docs, self.n_terms = tf.shape
        self.avg_len = float(self.doc_len.mean()) or 1.0
        self.idf_variant = idf_variant
        self.df = np.asarray((self.tf > 0).sum(axis=0)).ravel()
        self._cache = {}

    def idf(self):
        if self.idf_variant == "classic":
            return np.log((self.n_docs - self.df + 0.5) / (self.df + 0.5))
        return np.log(1 + (self.n_docs - self.df + 0.5) / (self.df + 0.5))

    def _column_matrix(self, key, build):
        """Матрица (документы × термы) в формате CSC; держим последние три, сетке k1/b хватает."""
        if key not in self._cache:
            self._cache[key] = build()
            if len(self._cache) > 3:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def normalized(self, b):
        """tf с нормировкой длины документа: tf / ((1 - b) + b · len / avglen)."""
        key = ("norm", float(b))
        if key in self._cache:
            return self._cache[key]

        def build():
            norm = (1 - b) + b * self.doc_len / self.avg_len
            coo = self.tf.tocoo()
            return sp.csc_matrix((coo.data / norm[coo.row], (coo.row, coo.col)), shape=self.tf.shape)

        return self._column_matrix(key, build)

    def saturated(self, k1, b):
        """Готовая оценка терма в документе: idf · tf · (k1 + 1) / (k1 · norm + tf)."""
        key = ("sat", float(k1), float(b))
        if key in self._cache:
            return self._cache[key]

        def build():
            norm = k1 * ((1 - b) + b * self.doc_len / self.avg_len)
            coo = self.tf.tocoo()
            data = (k1 + 1) * coo.data / (norm[coo.row] + coo.data)       # насыщение по tf
            matrix = sp.csc_matrix((data, (coo.row, coo.col)), shape=self.tf.shape)
            column_of = np.repeat(np.arange(self.n_terms), np.diff(matrix.indptr))
            matrix.data = (matrix.data * self.idf()[column_of]).astype(np.float32)
            return matrix

        return self._column_matrix(key, build)


class MultiFieldBM25:
    """BM25 по нескольким полям с весами. Считает оценку каждого документа по запросу."""

    def __init__(self, field_indexes, weights, idf_variant="lucene", saturation="combined", global_df=None):
        self.field_indexes = field_indexes            # поле -> FieldIndex
        self.weights = weights                        # поле -> вес
        self.saturation = saturation
        self.n_docs = next(iter(field_indexes.values())).n_docs
        self.n_terms = next(iter(field_indexes.values())).n_terms
        # idf для BM25F — по «объединённому» документу: терм встречается хотя бы в одном поле
        if global_df is None:
            present = sum((index.tf > 0) for index in field_indexes.values())
            global_df = np.asarray(present.sum(axis=0)).ravel()
        self.global_df = np.asarray(global_df, dtype=np.int64)
        pseudo = FieldIndex(sp.csr_matrix((self.n_docs, self.n_terms)), np.ones(self.n_docs), idf_variant)
        pseudo.df = self.global_df
        self.idf = pseudo.idf()

    def score(self, alternatives, term_ids, k1, b, with_matches=False):
        """Плотный вектор оценок длиной n_docs по альтернативам запроса.

        with_matches=True добавляет второй вектор — сколько слов запроса нашлось в документе."""
        total = np.zeros(self.n_docs, dtype=np.float64)
        matches = np.zeros(self.n_docs, dtype=np.int32)
        for alternative in alternatives:
            columns = [term_ids.get(term) for term in alternative.terms]
            if None in columns:
                continue                       # фраза есть не в каждом поле — здесь она не считается
            per_term = [self._term_score(column, k1, b, alternative.cap) for column in columns]
            # у фразы засчитываются только документы со всеми словами: минимум по термам
            score = alternative.weight * (per_term[0] if len(per_term) == 1 else np.minimum.reduce(per_term))
            total += score
            if with_matches and alternative.counts:
                matches += score > 0
        return (total, matches) if with_matches else total

    def _term_score(self, column, k1, b, cap=None):
        if self.saturation == "sum":           # отдельный BM25 по каждому полю, оценки складываются
            score = np.zeros(self.n_docs, dtype=np.float64)
            for field, index in self.field_indexes.items():
                matrix = index.saturated(k1, b)
                start, end = matrix.indptr[column:column + 2]
                score[matrix.indices[start:end]] += self.weights[field] * matrix.data[start:end]
            return score
        # BM25F: взвешенная частота по полям -> одно насыщение на терм
        rows, values = [], []
        for field, index in self.field_indexes.items():
            matrix = index.normalized(b)
            start, end = matrix.indptr[column:column + 2]
            rows.append(matrix.indices[start:end])
            values.append(matrix.data[start:end] * self.weights[field])
        weighted_tf = np.bincount(np.concatenate(rows), weights=np.concatenate(values), minlength=self.n_docs)
        idf = self.idf[column] if cap is None else min(self.idf[column], cap)
        return idf * (k1 + 1) * weighted_tf / (k1 + weighted_tf)


@dataclass
class SearchResult:
    query: str
    hits: pd.DataFrame          # товары выдачи + score, rank, group_size
    matched: int                # сколько товаров вообще подошли
    took_ms: float
    category: dict = None       # категория запроса (этап 6)
    max_price: float = None     # ограничение цены из запроса
    alternatives: list = None   # как запрос разобран (отладка)


class SearchEngine:
    """Индекс по каталогу + ранжирование: штрафы, буст категории, свёртка вариантов по group_id."""

    def __init__(self, products, categories, index_config, index, vocabulary, synonyms=None):
        self.products = products.reset_index(drop=True)
        self.index_config = index_config
        self.index = index                        # MultiFieldBM25
        self.vocabulary = vocabulary
        self.term_ids = {term: number for number, term in enumerate(vocabulary.df)}
        self.tokenizer = Tokenizer(index_config.tokenizer)
        self.synonyms = synonyms or Synonyms()
        self.category_names = dict(zip(categories["id"], categories["path"]))

        self.available = self.products["available"].to_numpy(dtype=bool)
        self.price = self.products["price"].to_numpy(dtype=np.float64)
        # товар без группы — сам себе группа, чтобы свёртка его не теряла
        self.group_key = self.products["group_id"].fillna(-self.products["id"]).to_numpy(dtype=np.int64)
        self.group_size = pd.Series(self.group_key).value_counts().reindex(self.group_key).to_numpy(dtype=np.int64)

        # категория каждого товара на трёх уровнях дерева: [корень, средний, лист]
        parent = dict(zip(categories["id"], categories["parent_id"]))
        levels = [[], [], []]
        for category in self.products["category_id"]:
            chain, node = [], int(category)
            while node is not None and len(chain) < 3:
                chain.append(node)
                upper = parent.get(node)
                node = None if upper is None or pd.isna(upper) else int(upper)
            chain.reverse()
            for level in range(3):
                levels[level].append(chain[min(level, len(chain) - 1)])
        self.category_levels = np.asarray(levels, dtype=np.int64)   # 3 × n_docs
        self.category_parent = {int(key): (None if pd.isna(value) else int(value)) for key, value in parent.items()}

    # --- построение, сохранение, загрузка ----------------------------------------------------
    @classmethod
    def build(cls, products, categories, index_config=None, synonyms=None, log=print):
        index_config = index_config or IndexConfig()
        tokenizer = Tokenizer(index_config.tokenizer)
        fields = index_config.fields
        started = time.time()

        columns = [products[field].fillna("").astype(str).tolist() for field in TEXT_FIELDS]
        if index_config.field_weights is None:
            columns = [[". ".join(parts) for parts in zip(*columns)]]  # одно серое поле search_text
        else:
            columns = [column for field, column in zip(TEXT_FIELDS, columns) if field in fields]

        # один проход по всем товарам: термы попадают в общий словарь, tf — в CSR-массивы
        term_ids = {}
        indices = {field: [] for field in fields}
        counts = {field: [] for field in fields}
        indptr = {field: [0] for field in fields}
        doc_len = {field: [] for field in fields}
        global_df = Counter()
        for parts in zip(*columns):
            seen = set()
            for field, text in zip(fields, parts):
                term_counts = tokenizer.count(text)
                for term, value in term_counts.items():
                    indices[field].append(term_ids.setdefault(term, len(term_ids)))
                    counts[field].append(value)
                indptr[field].append(len(indices[field]))
                doc_len[field].append(sum(term_counts.values()))
                seen.update(term_counts)
            global_df.update(seen)

        terms = sorted(term_ids, key=term_ids.get)
        global_df = np.asarray([global_df[term] for term in terms], dtype=np.int64)
        vocabulary = Vocabulary(terms, global_df, n_docs=len(products))
        weights = {field: 1.0 if index_config.field_weights is None else index_config.field_weights[field]
                   for field in fields}
        field_indexes = {
            field: FieldIndex(
                sp.csr_matrix((np.asarray(counts[field], dtype=np.float32), np.asarray(indices[field], dtype=np.int32),
                               np.asarray(indptr[field], dtype=np.int64)), shape=(len(products), len(terms))),
                np.asarray(doc_len[field]), index_config.idf_variant)
            for field in fields}
        index = MultiFieldBM25(field_indexes, weights, index_config.idf_variant, index_config.saturation, global_df)
        log(f"Индекс «{index_config.name}»: {len(terms)} термов, "
            f"{sum(item.tf.nnz for item in field_indexes.values())} ненулей за {time.time() - started:.1f} с")
        return cls(products, categories, index_config, index, vocabulary, synonyms)

    def save(self, directory):
        """Индекс на диск: meta.json + vocab.json + index.npz."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "tokenizer": asdict(self.index_config.tokenizer),
            "field_weights": self.index_config.field_weights,
            "idf_variant": self.index_config.idf_variant,
            "saturation": self.index_config.saturation,
            "fields": list(self.index_config.fields),
            "n_docs": len(self.products),
        }
        arrays = {"global_df": self.index.global_df}
        for field, item in self.index.field_indexes.items():
            arrays[f"{field}_indptr"] = item.tf.indptr
            arrays[f"{field}_indices"] = item.tf.indices
            arrays[f"{field}_data"] = item.tf.data
            arrays[f"{field}_doc_len"] = item.doc_len
        np.savez(directory / "index.npz", **arrays)
        (directory / "vocab.json").write_text(json.dumps(list(self.vocabulary.df), ensure_ascii=False), encoding="utf-8")
        (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, products, categories, directory, synonyms=None):
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if len(products) != meta["n_docs"]:
            raise ValueError(f"Индекс строился по {meta['n_docs']} товарам, в products.parquet их {len(products)}")
        index_config = IndexConfig(TokenizerConfig(**meta["tokenizer"]), meta["field_weights"],
                                   meta["idf_variant"], meta["saturation"])
        terms = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        weights = {field: 1.0 if meta["field_weights"] is None else meta["field_weights"][field]
                   for field in meta["fields"]}
        with np.load(directory / "index.npz") as data:
            global_df = data["global_df"]
            field_indexes = {
                field: FieldIndex(
                    sp.csr_matrix((data[f"{field}_data"], data[f"{field}_indices"], data[f"{field}_indptr"]),
                                  shape=(len(products), len(terms))),
                    data[f"{field}_doc_len"], meta["idf_variant"])
                for field in meta["fields"]}
            index = MultiFieldBM25(field_indexes, weights, meta["idf_variant"], meta["saturation"], global_df)
        vocabulary = Vocabulary(terms, global_df, n_docs=len(products))
        return cls(products, categories, index_config, index, vocabulary, synonyms)

    # --- поиск -------------------------------------------------------------------------------
    def expand(self, text, ranking):
        return QueryExpander(
            vocabulary=self.vocabulary, tokenizer=self.tokenizer,
            synonyms=self.synonyms if ranking.use_synonyms else None,
            layout=ranking.expand_layout, translit=ranking.expand_translit, typos=ranking.expand_typos,
            merge=ranking.expand_merge, expansion_weight=ranking.expansion_weight,
        ).expand(text)

    def search(self, query, k=10, ranking=None):
        """Выдача топ-k по запросу: оценка -> штрафы и буст -> свёртка вариантов по group_id."""
        ranking = ranking or RankingConfig()
        started = time.perf_counter()
        text, max_price = parse_price_constraint(clean_text(query))
        alternatives = self.expand(text, ranking)
        count_matches = ranking.coordination > 0
        scored = self.index.score(alternatives, self.term_ids, ranking.k1, ranking.b, count_matches)
        scores, matches = scored if count_matches else (scored, None)
        required = sum(alternative.counts for alternative in alternatives)
        if count_matches and required > 1:
            # товар, где нашлись оба слова запроса, важнее товара, где нашлось одно из двух
            scores *= (matches / required) ** ranking.coordination
        matched = int(np.count_nonzero(scores > 0))

        order = np.empty(0, dtype=np.int64)
        category = None
        if matched:
            if ranking.unavailable_penalty:
                scores *= np.where(self.available, 1.0, 1.0 - ranking.unavailable_penalty)
            if max_price is not None and ranking.price_penalty:
                over_price = self.price > max_price   # цена «по запросу» (0) превышением не считаем
                scores *= np.where(over_price, 1.0 - ranking.price_penalty, 1.0)
            pool = min(matched, max(10 * k, 100))     # запас на варианты внутри групп
            category = self.detect_category(self._order(scores, pool), ranking.category_min_share,
                                            ranking.category_mode)
            if ranking.category_boost and category["confident"] and category["level"] > 1:
                # корневая категория слишком широка: бустуем только 2-й и 3-й уровни
                top = self._order(scores, pool)
                inside = self.category_levels[category["level"] - 1][top] == category["id"]
                scores[top[inside]] *= 1.0 + ranking.category_boost
            while True:
                order = self._order(scores, pool)
                if not ranking.collapse_groups:
                    order = order[:k]
                    break
                collapsed = self._collapse(order, k, prefer_available=max_price is None)
                if len(collapsed) >= k or pool >= matched:
                    order = collapsed
                    break
                pool = min(matched, pool * 10)        # групп не хватило — берём более глубокий пул

        hits = self.products.iloc[order].copy()
        hits.insert(0, "score", np.round(scores[order], 4))
        hits.insert(1, "rank", np.arange(1, len(order) + 1))
        hits["group_size"] = self.group_size[order]
        return SearchResult(query, hits, matched, (time.perf_counter() - started) * 1000,
                            category, max_price, alternatives)

    def detect_category(self, order, min_share=0.5, mode="best"):
        """Категория запроса по топ-10 выдачи, без обучения (этап 6).

        best — категория лучшего результата: девять слабых результатов одной категории не могут
        «переголосовать» единственный сильный (так на запросе «max patrol» мыши перебивали MaxPatrol).
        mode — мода категорий в топ-10: на общих запросах чуть точнее, но может поднять не тот товар.

        Считаем от листа к среднему уровню и берём самый глубокий, где доля top-10 достаточно
        велика (confident=True). Корень в кандидатах не участвует: он покрывает почти весь каталог
        и ничего не уточняет. Без явного лидера для отображения берём средний уровень."""
        top = self._collapse(order, 10)
        if len(top) == 0:
            return None
        votes = []
        for level in (2, 1):                           # от листа к среднему; корень не годен ни для буста, ни для уточнений
            if mode == "mode":
                ids, amounts = np.unique(self.category_levels[level][top], return_counts=True)
                leader, count = int(ids[int(np.argmax(amounts))]), int(amounts.max())
            else:
                leader = int(self.category_levels[level][top[0]])
                count = int((self.category_levels[level][top] == leader).sum())
            votes.append({"id": leader, "level": level + 1, "share": count / len(top)})
        category = next((vote for vote in votes if vote["share"] >= min_share), votes[-1])
        category["confident"] = category["share"] >= min_share
        category["share"] = round(category["share"], 3)
        category["path"] = self.category_names.get(category["id"], "")
        return category

    def docs_in_category(self, category_id):
        """Маска товаров, у которых категория (или её потомок) — сам category_id."""
        return (self.category_levels == category_id).any(axis=0)

    @staticmethod
    def _order(scores, size):
        """Номера `size` лучших документов по убыванию оценки; при равенстве — по порядку в каталоге."""
        positive = np.flatnonzero(scores > 0)
        if len(positive) > size:
            positive = positive[np.argpartition(-scores[positive], size - 1)[:size]]
        return positive[np.argsort(-scores[positive], kind="stable")]

    def _collapse(self, order, limit, prefer_available=True):
        """Лучший товар каждой группы, пока не наберётся limit групп.

        Глобальный штраф недоступным на этом каталоге вредит (в них 2/3 товаров, в том числе
        нужные), поэтому порядок групп не трогаем, а внутри группы показываем доступный вариант,
        если он среди трёх лучших вариантов группы."""
        seen, kept = set(), []
        for position, doc in enumerate(order):
            key = self.group_key[doc]
            if key in seen:
                continue
            seen.add(key)
            if prefer_available and not self.available[doc]:
                same_group = np.flatnonzero(self.group_key[order[position:position + 3]] == key) + position
                on_sale = [candidate for candidate in same_group if self.available[order[candidate]]]
                if on_sale:
                    doc = order[on_sale[0]]
            kept.append(doc)
            if len(kept) >= limit:
                break
        return np.asarray(kept, dtype=np.int64)
