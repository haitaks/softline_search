"""Маленький каталог для тестов: 8 товаров, 2 группы вариантов, категории и цены."""
import pandas as pd

from search.bm25 import IndexConfig, SearchEngine
from search.text import TokenizerConfig


def products_frame():
    rows = [
        # id, group, available, name, vendor, code, price, category, path
        (1, 100, True, "Kaspersky Endpoint Security для бизнеса Стандартный, 1 год", "«Лаборатория Касперского»", "", 2500, 650,
         "Антивирусы и безопасность > Антивирусы для организаций"),
        (2, 100, False, "Kaspersky Endpoint Security для бизнеса Расширенный, 1 год", "«Лаборатория Касперского»", "", 3900, 650,
         "Антивирусы и безопасность > Антивирусы для организаций"),
        (3, 200, True, "Dr.Web Security Space, 1 ПК", "Доктор Веб", "", 1800, 3775,
         "Антивирусы и безопасность > Антивирусы для дома"),
        (4, 300, True, "Ноутбук Lenovo IdeaPad 15, 16 ГБ", "LENOVO", "82XQ", 54990, 70824,
         "Компьютеры > Ноутбуки"),
        (5, 301, True, "Сумка для ноутбука 15.6\"", "Defender", "", 1290, 83844,
         "Аксессуары к компьютерной технике > Сумки и чехлы для ноутбуков"),
        (6, 400, True, "Монитор Samsung 27-inch", "Samsung", "", 18990, 80843,
         "Компьютерная периферия > Мониторы"),
        (7, 500, True, "ИБП APC Smart-UPS 1500VA", "APC", "", 32000, 82080,
         "Компьютерная периферия > ИБП (Источники бесперебойного питания)"),
        (8, None, True, "Microsoft Office для дома и бизнеса 2024", "Программы и лицензии Microsoft", "", 12990, 1145,
         "Офисные программы > Офисные пакеты программ Microsoft Office"),
    ]
    return pd.DataFrame(rows, columns=["id", "group_id", "available", "name", "vendor", "vendor_code", "price",
                                       "category_id", "category_path"]).assign(
        group_id=lambda frame: frame["group_id"].astype("Int64"),
        id=lambda frame: frame["id"].astype("int64"),
        price=lambda frame: frame["price"].astype("float64"),
        category_id=lambda frame: frame["category_id"].astype("int32"),
        vendor_code=lambda frame: frame["vendor_code"].astype(str),
        url=lambda frame: "https://store.softline.ru/item/" + frame["id"].astype(str),
        params_text="", description=lambda frame: frame["name"].str.replace(",", " •", regex=False))


def categories_frame():
    rows = [
        (652, None, "Антивирусы и безопасность", 1, "Антивирусы и безопасность", "", ""),
        (650, 652, "Антивирусы для организаций", 2, "Антивирусы и безопасность", "Антивирусы для организаций", ""),
        (3775, 652, "Антивирусы для дома", 2, "Антивирусы и безопасность", "Антивирусы для дома", ""),
        (70186, None, "Компьютеры", 1, "Компьютеры", "", ""),
        (70824, 70186, "Ноутбуки", 2, "Компьютеры", "Ноутбуки", ""),
        (83740, None, "Аксессуары к компьютерной технике", 1, "Аксессуары к компьютерной технике", "", ""),
        (83844, 83740, "Сумки и чехлы для ноутбуков", 2, "Аксессуары к компьютерной технике", "Сумки и чехлы для ноутбуков", ""),
        (80842, None, "Компьютерная периферия", 1, "Компьютерная периферия", "", ""),
        (80843, 80842, "Мониторы", 2, "Компьютерная периферия", "Мониторы", ""),
        (82080, 80842, "ИБП (Источники бесперебойного питания)", 2, "Компьютерная периферия", "ИБП (Источники бесперебойного питания)", ""),
        (872, None, "Офисные программы", 1, "Офисные программы", "", ""),
        (1145, 872, "Офисные пакеты программ Microsoft Office", 2, "Офисные программы", "Офисные пакеты программ Microsoft Office", ""),
    ]
    frame = pd.DataFrame(rows, columns=["id", "parent_id", "name", "depth", "l1", "l2", "l3"])
    return frame.assign(id=frame["id"].astype("int64"), depth=frame["depth"].astype("int16")).assign(
        path=lambda data: data["name"] if False else data.apply(
            lambda row: f"{row['l1']} > {row['l2']}" if row["depth"] > 1 else row["l1"], axis=1))


def engine(weights=None):
    """Готовый движок на маленьком каталоге (без записи на диск)."""
    products, categories = products_frame(), categories_frame()
    index_config = IndexConfig(TokenizerConfig(), weights, "lucene", "combined")  # None — одно поле
    return SearchEngine.build(products, categories, index_config, log=lambda *args: None)
