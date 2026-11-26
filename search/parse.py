"""Этап 1. Парсинг фида: YML -> DataFrame.

Читает YML-фид (в том числе .gz) потоково, через lxml.etree.iterparse,
и складывает результат в два parquet-файла:

    data/products.parquet    — очищенные поля товаров + путь по дереву категорий
    data/categories.parquet  — дерево категорий (id, parent_id, имя, уровень, путь)

Запуск:  python -m search parse [--feed путь] [--out папка]
"""
import argparse
import gzip
import html
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
from lxml import etree

from . import config

# Значения параметров, которые ничего не говорят о товаре
PLACEHOLDER_VALUES = {"", "другое или отсутствует", "не определено"}

_INVISIBLE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u2028\u2029]")
_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
_SPACES = re.compile(r"\s+")


def clean_text(value):
    """Приводит текст фида к нормальному виду.

    В фиде встречаются: двойное экранирование («&amp;quot;»), неразрывные пробелы,
    невидимые символы (U+200B), разные варианты тире."""
    if not value:
        return ""
    text = html.unescape(html.unescape(value))
    text = unicodedata.normalize("NFKC", text)
    text = _DASHES.sub("-", text)
    text = _INVISIBLE.sub("", text)
    text = text.replace("\u00a0", " ")
    return _SPACES.sub(" ", text).strip()


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _open(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def iter_feed(path):
    """Даёт («category», id, parent_id, name) и («offer», элемент <offer>) по одному.

    Элементы освобождаются сразу после обработки, поэтому фид в 300 МБ читается
    с небольшим потреблением памяти."""
    with _open(path) as fh:
        context = etree.iterparse(fh, events=("end",), tag=("category", "offer"), huge_tree=True)
        for _, elem in context:
            if elem.tag == "category":
                yield "category", int(elem.get("id")), elem.get("parentId"), clean_text(elem.text)
            else:
                yield "offer", elem, None, None
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]


def build_category_tree(categories):
    """Из списка (id, parent_id, name) строит DataFrame с уровнями и путём до корня."""
    parents = {cid: int(parent) if parent is not None else None for cid, parent, _ in categories}
    names = {cid: name for cid, _, name in categories}

    rows = []
    for cid, name in names.items():
        chain, node, seen = [], cid, set()
        while node is not None and node not in seen and node in names and len(chain) < 10:
            seen.add(node)
            chain.append(names[node])
            node = parents.get(node)
        chain.reverse()  # от корня к листу
        levels = (chain + ["", "", ""])[:3]
        rows.append({
            "id": cid,
            "parent_id": parents.get(cid),
            "name": name,
            "depth": len(chain),
            "l1": levels[0],
            "l2": levels[1],
            "l3": levels[2],
            "path": " > ".join(chain),
        })
    frame = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    return frame.astype({"id": "int64", "parent_id": "Int64", "depth": "int16"})


def _offer_record(elem, cat_paths):
    params = []
    for param in elem.findall("param"):
        value = clean_text(param.text)
        if value.lower() not in PLACEHOLDER_VALUES:
            params.append((clean_text(param.get("name")), value))

    category_id = int(elem.findtext("categoryId"))
    group_id = elem.get("group_id")
    name = clean_text(elem.findtext("name"))
    record = {
        "id": int(elem.get("id")),
        "group_id": int(group_id) if group_id else None,
        "available": elem.get("available") == "true",
        "name": name,
        "vendor": clean_text(elem.findtext("vendor")),
        "vendor_code": clean_text(elem.findtext("vendorCode")),
        "url": clean_text(elem.findtext("url")),
        "price": _float(elem.findtext("price")),
        "oldprice": _float(elem.findtext("oldprice")),
        "category_id": category_id,
        "category_path": cat_paths.get(category_id, ""),
        "description": clean_text(elem.findtext("description")),
        "params_text": "; ".join(f"{key}: {value}" for key, value in params),
    }
    return record


def parse_feed(feed_path, log=print):
    """Парсит фид и возвращает (offers: DataFrame, categories: DataFrame)."""
    started = time.time()
    categories, records = [], []
    for kind, first, second, third in iter_feed(feed_path):
        if kind == "category":
            categories.append((first, second, third))
        else:
            if not records:
                cat_frame = build_category_tree(categories)
                cat_paths = dict(zip(cat_frame["id"], cat_frame["path"]))
            records.append(_offer_record(first, cat_paths))

    cat_frame = build_category_tree(categories)
    offers = pd.DataFrame(records).astype({
        "id": "int64", "group_id": "Int64", "available": "bool", "price": "float64",
        "oldprice": "float64", "category_id": "int32",
    })
    log(f"Прочитано {len(offers)} товаров и {len(cat_frame)} категорий за {time.time() - started:.1f} с")
    return offers, cat_frame


def save(offers, categories, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    offers.to_parquet(out_dir / config.PRODUCTS.name, index=False)
    categories.to_parquet(out_dir / config.CATEGORIES.name, index=False)


def load(data_dir=None):
    """Загружает products.parquet и categories.parquet."""
    data_dir = Path(data_dir) if data_dir else config.DATA
    return (pd.read_parquet(data_dir / config.PRODUCTS.name),
            pd.read_parquet(data_dir / config.CATEGORIES.name))


def main(argv=None):
    parser = argparse.ArgumentParser(description="YML-фид -> products.parquet")
    parser.add_argument("--feed", default=str(config.FEED))
    parser.add_argument("--out", default=str(config.DATA))
    args = parser.parse_args(argv)
    offers, categories = parse_feed(args.feed)
    save(offers, categories, args.out)
    print(f"Сохранено: {Path(args.out) / config.PRODUCTS.name}, {Path(args.out) / config.CATEGORIES.name}")


if __name__ == "__main__":
    main()
