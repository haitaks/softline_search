"""Собирает notebooks/01_experiments.ipynb: таблица экспериментов и примеры выдачи."""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# Умный поиск на BM25: эксперименты

Ноутбук повторяет этапы 4–6 плана: метрики золотого набора, таблица экспериментов
и примеры работы с движком. Всё считается кодом из пакета `search`, одинаково с `python -m search ...`.

**Как запускать:** из корня проекта (`/home/rosalvak/softline`), интерпретатор — `venv/bin/python`.
Индекс с диска грузится за ~3 секунды; если его нет, ячейка сборки построит его заново (~15 секунд).
"""),
    ("code", """import sys
from pathlib import Path

root = Path.cwd().resolve()
while not (root / "Mindbox.yml.gz.xml").exists() and root != root.parent:
    root = root.parent          # поднимаемся от notebooks/ до корня проекта
sys.path.insert(0, str(root))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)

from search import config, parse
from search.bm25 import RankingConfig
from search.evaluate import load_gold, evaluate, summarize
from search.experiments import EngineCache, experiments, grid_search, run, tune

products, categories = parse.load()
golden = load_gold(products, categories)
print(f"товаров: {len(products):,}; категорий: {len(categories):,}; запросов в золотом наборе: {len(golden)}")
"""),
    ("markdown", """## Каталог и золотой набор

Золотой набор собран в `search/build_gold.py`: 10 реальных запросов организаторов плюс синтетика
по плану и брифу. Релевантность задана читаемыми правилами (`g123` — группа, `c456` — категория,
`n/…/` — название, `v/…/` — производитель), а не списком id, поэтому её можно проверить глазами.
"""),
    ("code", """from search.build_gold import resolve

stats = []
for query in golden:
    stats.append({"запрос": query.query, "тип": query.type, "выборка": query.split,
                  "точных групп": len(query.targets), "близких групп": len(query.related),
                  "цена до": query.max_price or None})
pd.DataFrame(stats).groupby("тип").agg(запросов=("запрос", "size"),
                                       точных_групп=("точных групп", "median"),
                                       близких_групп=("близких групп", "median")).round(1)
"""),
    ("markdown", """## Движок и метрики

Итоговая конфигурация: BM25F по шести полям с общим насыщением, свёртка вариантов по `group_id`,
расширения запроса (раскладка, транслит, опечатки, слитные написания) и синонимы.
"""),
    ("code", """cache = EngineCache(products, categories)
engine = cache.final()

per_query = evaluate(engine, golden, RankingConfig())
print(summarize(per_query).round(3).to_string())
print()
print(per_query.groupby("type")[["hit@1", "hit@5", "hit@10", "ndcg@10"]].mean().round(3).to_string())
"""),
    ("markdown", """## Подбор свободных параметров на dev-половине

Каждый параметр перебирается на 90 запросах выборки dev. Меняем умолчание, только если выигрыш
больше 0.02 NDCG — иначе разница неотличима от шума. Так отсеялись `k1` и `b`:
на dev они давали +0.012, на test — минус.
"""),
    ("code", """tuned, grids = tune(cache, golden)
for parameter, table in grids.items():
    print(parameter)
    print(table.round(4).to_string())
    print()
"""),
    ("markdown", """## Таблица экспериментов

Каждая строка добавляет ровно одну вещь. Таблица сохраняется в `data/experiments.md` и в README.
"""),
    ("code", """table = run(experiments(tuned), cache, golden)
table[["Эксперимент", "hit@1 все", "hit@5 все", "hit@10 все", "mrr@10 все", "ndcg@10 все", "ndcg@10 test"]].round(3)
"""),
    ("markdown", """### Что видно из таблицы

* Лемматизация — самый крупный одиночный шаг: +0.09 NDCG.
* Веса полей «суммой оценок», как описано в плане, **ухудшают** поиск (0.618 → 0.590):
  один терм, повторившийся в нескольких полях, перебивает товар с обоими словами запроса.
  Настоящий BM25F с общим насыщением возвращает качество.
* Свёртка вариантов по `group_id` — самый дешёвый крупный выигрыш: +0.05.
* Расширения запроса (раскладка, транслит, опечатки) дают вместе +0.12.
* Штраф недоступным отклонён: две трети каталога помечены `available=false`, и штраф опускает нужные товары.
* Категорийный буст по моде выигрывает в среднем (+0.012), но поднимает не тот товар на флагманском
  запросе «astra linux». Оставлен вариант «категория лучшего результата»: он не может сдвинуть лучший результат.
"""),
    ("markdown", """## Выдача на реальных запросах организаторов

Десять запросов из файла заказчика. Для каждого — первый результат и его оценка (3 — целевой ответ).
"""),
    ("code", """real = [query for query in golden if query.type == "реальный"]
for query in real:
    result = engine.search(query.query, 3, RankingConfig())
    top = result.hits.iloc[0]
    mark = 3 if engine.group_key[result.hits.index[0]] in query.targets else 1
    print(f"{query.query[:38]:<40} {mark}  {top['name'][:64]}")
    print(f"{'':<40}    {top['vendor'][:40]} · {top['category_path'][-52:]}")
"""),
    ("markdown", """## Как движок понимает «трудные» запросы

Ниже — разбор запроса на альтернативы: что именно добавилось к исходным словам.
"""),
    ("code", """for text in ("kasprskey", "фтнвуыл", "мдаемон", "крипто про csp 5.0", "secretnet", "виндовс 11 про", "купить антивирус для офиса недорого"):
    result = engine.search(text, 3, RankingConfig())
    extra = [(alt.terms, alt.weight, alt.kind) for alt in result.alternatives if alt.kind != "term"]
    print(f"{text}\\n  -> {extra}\\n  -> {result.hits.iloc[0]['name'][:70] if len(result.hits) else 'ничего не найдено'}")
"""),
    ("markdown", """## Предложка: категории и комплементарные товары

`SuggestService` добавляет к выдаче уточнение категориями и товары из смежных категорий
(граф `data/complements.csv`).
"""),
    ("code", """from search.suggest import SuggestService

service = SuggestService(engine)
for text in ("ноутбук", "принтер kyocera", "ибп apc"):
    print(text)
    print("  исправление:", service.spell(text))
    print("  уточнить:", [(chip["name"], chip["count"]) for chip in service.categories(text, 3)])
    related = service.related(text, 3)
    print("  покупают вместе:", list(related["name"]) if len(related) else "—")
"""),
    ("markdown", """## Ограничения

* Золотой набор: 181 запрос, из них размечено вручную только 10 — остальные синтетические.
  Опечатки и раскладка порождены из базовых запросов и наследуют их разметку, поэтому метрики
  на этих типах оптимистичнее реальности.
* В фиде нет поисковой статистики, поэтому «покупают вместе» опирается на правила по категориям,
  а не на совместные покупки.
* Штраф за недоступность отклонён на этих данных; при другом составе каталога его стоит проверить заново.
"""),
]


def code_cell(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def markdown_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def main():
    notebook = {
        "cells": [markdown_cell(text) if kind == "markdown" else code_cell(text) for kind, text in CELLS],
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = Path(__file__).resolve().parent.parent / "search" / "notebooks" / "01_experiments.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Записано: {path}")


if __name__ == "__main__":
    main()
