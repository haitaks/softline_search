"""Командная строка: python -m search <команда>.

    parse       YML-фид -> data/products.parquet
    gold        собрать и проверить золотой набор data/gold.csv
    index       построить и сохранить индекс
    eval        метрики золотого набора (Hit@k, MRR, NDCG)
    experiments таблица экспериментов (этапы 5–6)
    search      поиск из консоли
    serve       HTTP-API и страница поиска
"""
import argparse
import sys


def cmd_parse(args):
    from . import parse
    products, categories = parse.parse_feed(args.feed)
    parse.save(products, categories, args.out)
    print(f"Товаров: {len(products)}, категорий: {len(categories)}")


def cmd_gold(args):
    from . import build_gold, parse
    products, categories = parse.load()
    frame = build_gold.build(products, categories,
                             build_gold.config.REAL_QUERIES_XLSX if build_gold.config.REAL_QUERIES_XLSX.exists() else None)
    path = build_gold.save(frame, args.out)
    print(f"Записано {len(frame)} запросов: {path}")


def cmd_index(args):
    from . import config, parse
    from .bm25 import IndexConfig, SearchEngine
    from .text import TokenizerConfig
    products, categories = parse.load()
    index_config = IndexConfig(TokenizerConfig(), config.DEFAULT_FIELD_WEIGHTS, "lucene", "combined")
    engine = SearchEngine.build(products, categories, index_config)
    engine.save(config.INDEX_DIR / index_config.name)
    print(f"Индекс сохранён: {config.INDEX_DIR / index_config.name}")


def cmd_eval(args):
    from . import parse
    from .bm25 import RankingConfig
    from .evaluate import evaluate, load_gold, summarize
    from .experiments import EngineCache
    products, categories = parse.load()
    golden = load_gold(products, categories)
    engine = EngineCache(products, categories, log=print).final()
    per_query = evaluate(engine, golden, RankingConfig(), args.k)
    print(summarize(per_query).round(3).to_string())
    print()
    print(summarize(per_query, "type").round(3).to_string())
    if args.verbose:
        print()
        print(per_query.sort_values("ndcg@10").round(3).to_string(index=False))


def cmd_experiments(args):
    from .experiments import main
    main()


def cmd_search(args):
    from .experiments import EngineCache
    from . import parse
    products, categories = parse.load()
    engine = EngineCache(products, categories, log=lambda *a: None).final()
    result = engine.search(args.query, args.k)
    print(f"{result.matched} товаров подошло, {result.took_ms:.1f} мс"
          + (f", категория: {result.category['path']}" if result.category else ""))
    for _, hit in result.hits.iterrows():
        price = f"{hit['price']:.0f} ₽" if hit["price"] else "цена по запросу"
        print(f"{hit['rank']:>2}. {hit['score']:6.2f}  {price:>12}  {hit['name'][:88]}")
        print(f"    {hit['vendor']} · {hit['category_path']}")


def cmd_serve(args):
    import uvicorn
    uvicorn.run("search.api:app", host=args.host, port=args.port, reload=args.reload)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m search", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("parse", help="YML-фид -> parquet")
    p.add_argument("--feed", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=lambda args: cmd_parse(_with_defaults(args, feed=True, out=True)))

    p = sub.add_parser("gold", help="собрать золотой набор")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_gold)

    sub.add_parser("index", help="построить индекс").set_defaults(func=cmd_index)

    p = sub.add_parser("eval", help="метрики на золотом наборе")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_eval)

    sub.add_parser("experiments", help="таблица экспериментов").set_defaults(func=cmd_experiments)

    p = sub.add_parser("search", help="поиск из консоли")
    p.add_argument("query", nargs="+")
    p.add_argument("-k", type=int, default=10)
    p.set_defaults(func=lambda args: cmd_search(_join(args)))

    p = sub.add_parser("serve", help="HTTP-API и страница")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


class _Query(str):
    """Запрос, склеенный из слов после команды search."""


def _join(args):
    args.query = _Query(" ".join(args.query))
    return args


def _with_defaults(args, feed=False, out=False):
    from . import config
    if feed and not args.feed:
        args.feed = str(config.FEED)
    if out and not args.out:
        args.out = str(config.DATA)
    return args


if __name__ == "__main__":
    sys.exit(main())
