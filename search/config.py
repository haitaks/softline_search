"""Пути к данным и параметры по умолчанию."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # корень проекта (там лежат фид и venv)
PKG = Path(__file__).resolve().parent          # пакет search/
DATA = PKG / "data"

FEED = ROOT / "Mindbox.yml.gz.xml"
PRODUCTS = DATA / "products.parquet"
CATEGORIES = DATA / "categories.parquet"
GOLD = DATA / "gold.csv"
REAL_QUERIES_XLSX = ROOT / "Выборка поисковых запросов.xlsx"
SYNONYMS = DATA / "synonyms.csv"
COMPLEMENTS = DATA / "complements.csv"
INDEX_DIR = DATA / "index"

# Классический BM25: свободные параметры, найденные сеткой в notebooks/01_experiments.ipynb
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

# Веса полей из плана (этап 5)
DEFAULT_FIELD_WEIGHTS = {
    "name": 3.0,
    "vendor_code": 3.0,
    "vendor": 2.0,
    "category_path": 1.0,
    "params_text": 1.0,
    "description": 0.5,
}
