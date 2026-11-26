"""Таблица экспериментов: от наивного BM25 до категорийного буста, по одному изменению на строку.

Каждая строка отличается от предыдущей ровно одной вещью (этап 5 плана: «меняйте одну вещь
за раз и сверяйтесь с метриками»). Свободные параметры подбираются сеткой на dev-половине
золотого набора, итоговая таблица считается на всех запросах, на test и на реальных запросах.

Запуск из notebooks/01_experiments.ipynb или:  python -m search.experiments
"""
from dataclasses import dataclass, replace

import pandas as pd

from . import config
from .bm25 import NAIVE_RANKING, IndexConfig, RankingConfig, SearchEngine
from .evaluate import evaluate, load_gold, summarize
from .text import Synonyms, TokenizerConfig

# Наименее «умная» токенизация — точка отсчёта: только нижний регистр и резка по \w+.
CUT_WORDS = TokenizerConfig(lemmatize="none", stop_words=False, camel_split=False,
                            compound_parts=False, unify_script=False, min_len=1)
FINAL_INDEX = IndexConfig(TokenizerConfig(), config.DEFAULT_FIELD_WEIGHTS, "lucene", "combined")
TUNED_PARAMETERS = ("k1", "b", "unavailable_penalty", "expansion_weight", "category_boost", "price_penalty")

# Что включено в итоговом ранжировании, кроме параметров из сетки.
FINAL_RANKING = dict(collapse_groups=True, expand_layout=True, expand_translit=True, expand_merge=True,
                     expand_typos=True, use_synonyms=True, coordination=1.0)


@dataclass(frozen=True)
class Experiment:
    name: str
    change: str                 # что изменилось по сравнению с предыдущей строкой
    index: IndexConfig
    ranking: RankingConfig


def _ranking(tuned, **changes):
    """Строка таблицы: наивное ранжирование + подобранные параметры + то, что включила эта строка."""
    defaults = {name: getattr(RankingConfig(), name) for name in TUNED_PARAMETERS}
    return replace(NAIVE_RANKING, **{**defaults, **tuned, **changes})


def experiments(tuned=None):
    """Строки таблицы экспериментов; tuned — параметры, найденные tune() на dev."""
    tuned = tuned or {}
    single = lambda tokenizer, variant="classic": IndexConfig(tokenizer, None, variant)
    weights = config.DEFAULT_FIELD_WEIGHTS
    tokenization = [
        ("+ стоп-слова", "убраны «для», «купить», «цена» и прочие пустые слова",
         single(replace(CUT_WORDS, stop_words=True))),
        ("+ лемматизация", "pymorphy3: форма слова заменяется леммой",
         single(replace(CUT_WORDS, stop_words=True, lemmatize="lemma"))),
        ("+ лемма и исходная форма", "лемма добавляется, а не заменяет: страховка от ошибок в брендах",
         single(replace(CUT_WORDS, stop_words=True, lemmatize="both"))),
        ("+ разбор слов", "артикулы целиком и по частям, camelCase, слипшиеся слова, чужие буквы",
         single(TokenizerConfig())),
        ("+ неотрицательный idf", "ln(1 + …) вместо классического idf: частые слова не дают минус",
         single(TokenizerConfig(), "lucene")),
        ("+ веса полей: сумма оценок", "name ×3, vendor_code ×3, vendor ×2, категория ×1, параметры ×1, описание ×0,5",
         IndexConfig(TokenizerConfig(), weights, "lucene", "sum")),
        ("BM25F: общее насыщение", "частоты по полям складываются до насыщения — одно слово не перебивает два",
         IndexConfig(TokenizerConfig(), weights, "lucene", "combined")),
    ]
    # Шаги ранжирования накопительные: каждая строка добавляет одну вещь к предыдущей.
    steps, enabled = [], {}
    for name, change, changes in [
        ("+ свёртка вариантов по group_id",
         "в выдаче один представитель группы; внутри группы — доступный вариант", dict(collapse_groups=True)),
        ("+ штраф недоступным",
         f"сетка на dev попробовала и отклонила: 2/3 каталога недоступны, штраф вредит "
         f"(принято {tuned.get('unavailable_penalty', 0.0):.2f})", {}),
        ("+ раскладка, транслит и слитные написания",
         "«фтнвуыл» -> anydesk, «касперски» -> kaspersky, «крипто про» -> криптопро",
         dict(expand_layout=True, expand_translit=True, expand_merge=True)),
        ("+ опечатки", "неизвестное слово исправляется на ближайшее из каталога", dict(expand_typos=True)),
        ("+ синонимы", "жаргон и аббревиатуры через data/synonyms.csv", dict(use_synonyms=True)),
        ("+ доля найденных слов", "товар, где нашлись все слова запроса, важнее товара с одним словом",
         dict(coordination=1.0)),
        ("+ категорийный буст: мода топ-10",
         "категория запроса по моде в топ-10; на «astra linux» поднимает не тот товар",
         dict(category_mode="mode")),
        ("+ категорийный буст: категория лучшего результата",
         "так и оставлено: буст не может сдвинуть лучший результат", dict(category_mode="best")),
    ]:
        enabled.update(changes)
        steps.append((name, change, dict(enabled)))
    rows = [Experiment("Наивный BM25", "одно поле search_text, нижний регистр, резка по \\w+",
                       single(TokenizerConfig.naive()), NAIVE_RANKING)]
    rows += [Experiment(name, change, index, NAIVE_RANKING) for name, change, index in tokenization]
    rows += [Experiment(name, change, FINAL_INDEX, _ranking(tuned, **changes)) for name, change, changes in steps]
    return rows


class EngineCache:
    """Движки по конфигурации индекса: с диска, если индекс уже построен, иначе строит и сохраняет."""

    def __init__(self, products, categories, rebuild=False, log=print):
        self.products, self.categories, self.rebuild, self.log = products, categories, rebuild, log
        self.synonyms = None
        self._engines = {}

    def get(self, index_config):
        if index_config.name not in self._engines:
            path = config.INDEX_DIR / index_config.name
            if path.exists() and not self.rebuild:
                engine = SearchEngine.load(self.products, self.categories, path)
            else:
                engine = SearchEngine.build(self.products, self.categories, index_config, log=self.log)
                engine.save(path)
            self._engines[index_config.name] = engine
        return self._engines[index_config.name]

    def final(self):
        """Итоговый движок со словарём синонимов."""
        engine = self.get(FINAL_INDEX)
        if self.synonyms is None:
            self.synonyms = Synonyms.load(engine.tokenizer, config.SYNONYMS)
        engine.synonyms = self.synonyms
        return engine


def run(experiments_, cache, golden, log=print):
    """Метрики каждой строки: на всех запросах, на test и отдельно на реальных запросах."""
    rows = []
    cache.final()
    for experiment in experiments_:
        engine = cache.get(experiment.index)
        per_query = evaluate(engine, golden, experiment.ranking)
        row = {"Эксперимент": experiment.name, "Что изменилось": experiment.change}
        for label, subset in (("все", per_query), ("test", per_query[per_query["split"] == "test"]),
                              ("реальные", per_query[per_query["type"] == "реальный"])):
            mean = subset[["hit@1", "hit@5", "hit@10", "mrr@10", "ndcg@10"]].mean()
            row.update({f"{metric} {label}": value for metric, value in mean.items()})
        row["мс / запрос"] = per_query["ms"].mean()
        rows.append(row)
        log(f"  {experiment.name}: ndcg@10 все={row['ndcg@10 все']:.3f} test={row['ndcg@10 test']:.3f}")
    return pd.DataFrame(rows)


def grid_search(engine, golden, ranking, parameter, values, split="dev"):
    """Перебирает один параметр ранжирования; метрики — на dev-половине набора."""
    subset = [query for query in golden if query.split == split] if split else golden
    rows = []
    for value in values:
        per_query = evaluate(engine, subset, replace(ranking, **{parameter: value}))
        rows.append({parameter: value, **summarize(per_query).iloc[0].drop("n").to_dict()})
    return pd.DataFrame(rows).set_index(parameter)


def _best(table, parameter, default, metric="ndcg@10", tolerance=0.02):
    """Лучшее значение параметра: меняем умолчание, только если выигрыш на dev больше tolerance.

    Меньший выигрыш неотличим от шума: на 90 запросах 0,02 — это один-два запроса.
    Так отсеялась подгонка k1/b: на dev они давали +0,012, на test — минус."""
    if default not in table.index:
        raise ValueError(f"в сетке нет текущего значения {parameter}={default!r}")
    best = table[metric].idxmax()
    return best if table.loc[best, metric] > table.loc[default, metric] + tolerance else default


def tune(cache, golden, log=print, splits=("dev",)):
    """Последовательный подбор свободных параметров на dev-половине: по одной вещи за раз.

    Возвращает (подобранные параметры, таблицы сеток)."""
    engine = cache.final()
    subset = [query for query in golden if query.split in splits]
    ranking = _ranking({})
    tuned, grids = {}, {}
    steps = [  # (параметр, заголовок, значения; первое — умолчание RankingConfig)
        ("k1", "k1", [1.5, 0.3, 0.6, 0.9, 1.2, 2.0]),
        ("b", "b", [0.75, 0.0, 0.2, 0.35, 0.5, 0.9]),
        ("unavailable_penalty", "штраф недоступным", [0.0, 0.05, 0.1, 0.2, 0.35, 0.5]),
        ("expansion_weight", "вес расширений", [0.5, 0.3, 0.75, 1.0]),
        ("category_boost", "категорийный буст", [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]),
        ("price_penalty", "штраф за цену", [0.2, 0.0, 0.35, 0.5, 0.75, 1.0]),
    ]
    for parameter, title, values in steps:
        table = grid_search(engine, subset, ranking, parameter, values, split=None)
        grids[parameter] = table
        tuned[parameter] = _best(table, parameter, getattr(ranking, parameter))
        ranking = replace(ranking, **{parameter: tuned[parameter]})
        log(f"Подбор «{title}»: " + ", ".join(f"{index}={value:.4f}" for index, value in table["ndcg@10"].items())
            + f"  ->  {tuned[parameter]}")
    return tuned, grids


def to_markdown(table):
    """Таблица экспериментов в markdown для README."""
    frame = table[["Эксперимент", "hit@1 все", "hit@5 все", "hit@10 все", "mrr@10 все", "ndcg@10 все",
                   "ndcg@10 test", "ndcg@10 реальные", "мс / запрос"]].copy()
    for column in frame.columns[1:-1]:
        frame[column] = frame[column].map(lambda value: f"{value:.3f}".replace("0.", ".", 1))
    frame["мс / запрос"] = frame["мс / запрос"].map(lambda value: f"{value:.1f}")
    frame.columns = ["Эксперимент", "Hit@1", "Hit@5", "Hit@10", "MRR@10", "NDCG@10", "NDCG@10 test",
                     "NDCG@10 реальные", "мс/запрос"]
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def main(argv=None):
    from .parse import load
    products, categories = load()
    golden = load_gold(products, categories)
    cache = EngineCache(products, categories)
    tuned, grids = tune(cache, golden)
    table = run(experiments(tuned), cache, golden)
    config.DATA.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.DATA / "experiments.csv", index=False)
    (config.DATA / "experiments.md").write_text(to_markdown(table) + "\n", encoding="utf-8")
    (config.DATA / "tuned.json").write_text(pd.Series(tuned).to_json(), encoding="utf-8")
    for parameter, grid in grids.items():
        grid.to_csv(config.DATA / f"grid_{parameter}.csv")
    print(to_markdown(table))


if __name__ == "__main__":
    main()
