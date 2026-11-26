"""Этап 4. Метрики на золотом наборе: Hit@k, MRR@k, NDCG@k.

Релевантность оценивается на уровне групп: если среди вариантов группы есть нужный товар,
группа считается найденной, каким бы из вариантов она ни была показана. Для запросов с ценой
показанный товар сам должен укладываться в бюджет.

Оценки релевантности: 3 — точное совпадение (targets), 1 — близкое (related), 0 — остальное.
"""
from dataclasses import dataclass
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .bm25 import RankingConfig
from .build_gold import resolve

METRICS = ["hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10", "ms"]


@dataclass(frozen=True)
class GoldenQuery:
    query: str
    type: str
    split: str
    source: str
    targets: frozenset   # ключи групп (group_id, а без группы −id) с оценкой 3
    related: frozenset   # ключи групп с оценкой 1
    max_price: float = 0.0


def load_gold(products, categories, path=None):
    """Читает gold.csv и превращает правила релевантности в множества групп."""
    path = Path(path) if path else config.GOLD
    frame = pd.read_csv(path, keep_default_na=False)
    groups = products["group_id"].fillna(-products["id"]).to_numpy()
    price = products["price"].to_numpy()
    golden = []
    for _, row in frame.iterrows():
        max_price = float(row["max_price"]) if row["max_price"] else 0.0
        masks = []
        for column in ("targets", "related"):
            mask = resolve(row[column], products, categories) if row[column] else np.zeros(len(products), bool)
            if max_price:
                mask = mask & (price > 0) & (price <= max_price)   # без «=»: правило кешируется
            masks.append(frozenset(groups[mask].tolist()))
        golden.append(GoldenQuery(row["query"], row["type"], row["split"], row["source"],
                                  masks[0], masks[1], max_price))
    return golden


def grades(result, query, group_key, price):
    """Оценки релевантности показанных товаров: 3, 1 или 0."""
    marks = []
    for doc in result.hits.index:
        key = group_key[doc]
        if query.max_price and not 0 < price[doc] <= query.max_price:
            marks.append(0)
        elif key in query.targets:
            marks.append(3)
        elif key in query.related:
            marks.append(1)
        else:
            marks.append(0)
    return marks


def ndcg(marks, k, n_targets, n_related, collapsed=True):
    """NDCG@k. Идеальная выдача — сначала все точные совпадения, затем близкие.

    Без свёртки по группам в выдаче может стоять сколько угодно товаров одной группы, поэтому
    точных совпадений в идеале хватает на все k позиций; со свёрткой их не больше, чем групп."""
    gains = [(2 ** mark - 1) / log2(rank + 2) for rank, mark in enumerate(marks[:k])]
    exact = min(k, n_targets) if collapsed else k
    ideal = [3] * exact + [1] * min(k - exact, n_related)
    best = sum((2 ** mark - 1) / log2(rank + 2) for rank, mark in enumerate(ideal))
    return sum(gains) / best if best else 0.0


def evaluate(engine, golden, ranking=None, k=10):
    """Метрики по каждому запросу золотого набора."""
    ranking = ranking or RankingConfig()
    collapsed = ranking.collapse_groups
    rows = []
    for query in golden:
        result = engine.search(query.query, k, ranking)
        marks = grades(result, query, engine.group_key, engine.price)
        first = next((rank + 1 for rank, mark in enumerate(marks) if mark), 0)
        rows.append({
            "query": query.query,
            "type": query.type,
            "split": query.split,
            "hit@1": float(bool(marks) and marks[0] > 0),
            "hit@5": float(0 < first <= 5),
            "hit@10": float(first > 0),
            "mrr@10": 1.0 / first if first else 0.0,
            "ndcg@10": ndcg(marks, k, len(query.targets), len(query.related - query.targets), collapsed),
            "ms": result.took_ms,
            "matched": result.matched,
        })
    return pd.DataFrame(rows)


def summarize(per_query, by=None):
    """Средние метрики: по всем запросам или в разрезе признака by (тип, выборка)."""
    if not by:
        table = per_query[METRICS].mean().to_frame("все").T
    else:
        table = per_query.groupby(by, sort=False)[METRICS].mean()
    table.insert(0, "n", len(per_query) if not by else per_query.groupby(by, sort=False).size())
    return table
