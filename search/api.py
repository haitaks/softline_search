"""Этап 7. HTTP-API на FastAPI и простая страница поиска.

Запуск:

    python -m search serve --port 8000
    # или
    uvicorn search.api:app --port 8000

Маршруты:

    GET /                 страница поиска (static/index.html)
    GET /api/search?q=…&k=10   выдача: товары со score, категория запроса, разбор запроса
    GET /api/suggest?q=…       «возможно, вы имели в виду», категории для уточнения, комплементарные товары
    GET /api/categories?q=…    только категории для уточнения
    GET /api/product/{id}      карточка товара
    GET /health                состояние индекса
"""
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, parse
from .bm25 import RankingConfig, SearchEngine
from .suggest import SuggestService
from .text import Synonyms

STATIC = Path(__file__).resolve().parent / "static"
HIT_COLUMNS = ["id", "name", "vendor", "price", "url", "category_path", "available", "group_id"]


def load_engine(data_dir=None, index_dir=None, ranking=None):
    """Загружает каталог и готовый индекс с диска; синонимы — из CSV."""
    products, categories = parse.load(data_dir)
    index_dir = Path(index_dir) if index_dir else config.INDEX_DIR
    candidates = sorted(index_dir.glob("fields-combined-lucene-full"))
    if not candidates:
        raise FileNotFoundError(
            f"индекс не найден в {index_dir}. Соберите его: python -m search index")
    engine = SearchEngine.load(products, categories, candidates[-1])
    if config.SYNONYMS.exists():
        engine.synonyms = Synonyms.load(engine.tokenizer, config.SYNONYMS)
    return engine


def create_app(engine=None, ranking=None, load=load_engine):
    """Приложение вокруг готового движка; load вызывается при первом запросе, если движка нет."""
    app = FastAPI(title="Умный поиск store.softline.ru", version="0.1.0")
    state = {"engine": engine, "ranking": ranking or RankingConfig(), "ready_ms": None}
    service = {"suggest": None}

    def get_engine():
        if state["engine"] is None:
            started = time.perf_counter()
            state["engine"] = load()
            state["ready_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return state["engine"]

    def get_suggest():
        if service["suggest"] is None:
            service["suggest"] = SuggestService(get_engine())
        return service["suggest"]

    @app.get("/health")
    def health():
        return {"status": "ok", "engine_loaded": state["engine"] is not None,
                "ready_ms": state["ready_ms"]}

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1, description="поисковый запрос"),
               k: int = Query(10, ge=1, le=50)):
        result = get_engine().search(q, k, state["ranking"])
        return {
            "query": q,
            "took_ms": round(result.took_ms, 1),
            "matched": result.matched,
            "max_price": result.max_price,
            "category": result.category,
            "suggested_query": _corrected(get_suggest(), q),
            "alternatives": [{"terms": list(alt.terms), "weight": alt.weight, "kind": alt.kind}
                             for alt in result.alternatives if alt.kind != "term"],
            "hits": _records(result.hits),
        }

    @app.get("/api/suggest")
    def suggest(q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=20)):
        suggester = get_suggest()
        return {
            "query": q,
            "corrected": _corrected(suggester, q),
            "categories": suggester.categories(q, k),
            "related": _records(suggester.related(q, k)),
        }

    @app.get("/api/categories")
    def categories(q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=20)):
        result = get_engine().search(q, 10, state["ranking"])
        return {"query": q, "category": result.category, "categories": get_suggest().categories(q, k)}

    @app.get("/api/product/{product_id}")
    def product(product_id: int):
        engine = get_engine()
        found = engine.products[engine.products["id"] == product_id]
        if found.empty:
            raise HTTPException(status_code=404, detail="товар не найден")
        row = found.iloc[0]
        return {column: _value(row[column]) for column in
                ["id", "name", "vendor", "vendor_code", "price", "url", "category_path",
                 "description", "params_text", "available", "group_id"]}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(Exception)
    def on_error(request, exc):  # чтобы страница получала понятную ошибку, а не пустоту
        return JSONResponse(status_code=500, content={"error": str(exc)})

    return app


def _corrected(suggester, query):
    """«Возможно, вы имели в виду» — только когда каталог знает исправление лучше исходного."""
    try:
        corrected = suggester.spell(query)
    except Exception:
        return None
    return corrected if corrected and corrected.lower() != query.strip().lower() else None


def _records(frame):
    """DataFrame выдачи -> список словарей для JSON."""
    if frame is None or len(frame) == 0:
        return []
    shown = [column for column in HIT_COLUMNS + ["score", "rank", "group_size"] if column in frame.columns]
    return [{column: _value(row[column]) for column in shown} for _, row in frame[shown].iterrows()]


def _value(value):
    """numpy/pandas значения -> обычные Python-типы для JSON."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    if pd.isna(value) if not isinstance(value, (list, dict)) else False:
        return None
    return value


app = create_app()
