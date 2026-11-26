"""Этап 4. Сборка золотого набора data/gold.csv.

Источники:
  * 10 реальных запросов из «Выборка поисковых запросов.xlsx» (дали организаторы) с разметкой
    по их целевым ответам;
  * синтетические запросы разных типов по плану (точные, общие, с брендом, с опечатками,
    с ценой) и по брифу хакатона (жаргон, раскладка, транслит). Опечатки и неправильная
    раскладка порождаются из базового запроса, поэтому наследуют его разметку.

Релевантность задана правилами, а не списком id, чтобы её можно было прочитать и проверить:

    g123            все товары группы (варианты одной программы)
    c456            все товары категории вместе с подкатегориями
    n/выражение/    товары, у которых название подходит под регулярное выражение
    v/выражение/    товары, у которых производитель подходит под регулярное выражение
    A & B           пересечение правил,  A | B  — объединение

Запуск:  python -m search.build_gold     (пишет data/gold.csv и печатает проверку правил)
"""
import csv
import re
from pathlib import Path

import pandas as pd

from . import config
from .text import switch_layout

MS = "v/^Программы и лицензии Microsoft/"

# (запрос, тип, точные совпадения [оценка 3], близкие [оценка 1], макс. цена, базовый запрос)
GOLD = [
    # --- реальные запросы: разметка по целевым ответам организаторов -------------------------------
    ("astra linux", "реальный", "v/^Группа Астра/ & n/Astra Linux/", "v/^Группа Астра/"),
    ("Microsoft Office для дома и бизнеса", "реальный", "n/Microsoft Office для дома и бизнеса/",
     "n/Microsoft Office для дома/ & v/Microsoft/ | n/Microsoft 365 для дома/"),
    ("kaspersky small office security", "реальный", "n/Kaspersky Small Office Security/"),
    ("крипто про csp 5.0", "реальный", "n/КриптоПро CSP.*5\\.0/", "n/КриптоПро CSP/"),
    ("anydesk", "реальный", "v/^AnyDesk$/"),
    ("кибер бэкап", "реальный", "n/Кибер\\s?Бэкап/", "c1033"),
    ("сканер-вс", "реальный", "n/СКАНЕР-ВС/i"),
    ("мтс", "реальный", "v/^МТС Линк/ & n/Webinar/", "v/^МТС Линк/"),
    ("max patrol", "реальный", "n/MaxPatrol Endpoint Protection Platform/", "n/MaxPatrol/"),
    ("365", "реальный", "n/Microsoft 365 для семьи/", "n/Microsoft 365/ & v/Microsoft/"),

    # --- точные: конкретный продукт ----------------------------------------------------------------
    ("kaspersky endpoint security", "точный", "n/Kaspersky Endpoint Security/"),
    ("dr web security space", "точный", "n/Dr\\.?\\s?Web Security Space/i", "n/Dr\\.?\\s?Web .*Security Suite/i"),
    ("adobe acrobat pro", "точный", "n/Acrobat Pro/", "n/Acrobat Standard/"),
    ("coreldraw graphics suite", "точный", "n/CorelDRAW Graphics Suite/", "n/CorelDRAW Essentials/"),
    ("nanocad 26", "точный", "n/nanoCAD 26/", "n/nanoCAD/"),
    ("компас 3d", "точный", "v/^АСКОН/ & n/КОМПАС-3D/i", "v/^АСКОН/"),
    ("гранд-смета", "точный", "n/Гранд-Смета/i"),
    ("secret net studio", "точный", "n/Secret Net Studio/i"),
    ("континент 4", "точный", "n/Континент, Версия 4/", "v/^Код безопасности/ & n/Континент/"),
    ("ред ос", "точный", "n/РЕД ОС/", "v/^РЕД СОФТ/"),
    ("windows 11 pro", "точный", "n/Windows 11 Pro/"),
    ("windows server 2019", "точный", MS + " & n/Windows Server.*2019/", MS + " & n/Windows Server/"),
    ("visual studio professional", "точный", "n/Visual Studio Professional/", "n/Visual Studio Enterprise/"),
    ("adobe illustrator", "точный", "n/Illustrator/"),
    ("premiere pro", "точный", "n/Premiere Pro/", "n/Premiere Elements/"),
    ("camtasia", "точный", "n/Camtasia/"),
    ("snagit", "точный", "n/Snag[Ii]t/"),
    ("archicad", "точный", "n/Archicad/"),
    ("mathcad", "точный", "n/Mathcad/i"),
    ("docsvision", "точный", "n/DocsVision/i"),
    ("directum", "точный", "n/Directum/i"),
    ("битрикс24", "точный", "n/Битрикс24/", "v/^1С-Битрикс/"),
    ("postgres pro", "точный", "n/Postgres\\s?Pro/i", "n/PostgreSQL/i"),
    ("vmware vsphere", "точный", "v/^VMware/ & n/vSphere/", "v/^VMware/"),
    ("autocad", "точный", "v/^Autodesk/ & n/AutoCAD/", "n/AutoCAD/i"),
    ("finereader 15", "точный", "n/FineReader 15/", "n/FineReader/"),
    ("mdaemon", "точный", "n/MDaemon/"),
    ("ноутбук lenovo", "точный", "c70824 & v/^LENOVO/"),
    ("ноутбук asus", "точный", "c70824 & v/^ASUS/"),
    ("монитор samsung", "точный", "c80843 & v/^Samsung/"),
    ("монитор 27", "точный", "c80843 & n/27(?:\\.0)?-inch/"),
    ("процессор intel core i7", "точный", "c74232 & n/Intel Core i7/"),
    ("процессор amd ryzen", "точный", "c74232 & n/Ryzen/"),
    ("видеокарта nvidia", "точный", "c77963 & v/^NVIDIA/"),
    ("оперативная память kingston", "точный", "c76963 & v/^Kingston/"),
    ("ssd samsung", "точный", "c79574 & v/^Samsung/"),
    ("ибп apc", "точный", "c82080 & v/^APC/", "c82014 & v/^APC/ | c131130 & v/^APC/ | c83736 & v/^APC/"),
    ("ибп 1500va", "точный", "c82080 & n/1500\\s?VA/i"),
    ("коммутатор d-link", "точный", "c85741 & v/^D-LINK/"),
    ("роутер mikrotik", "точный", "c85353 & v/^MikroTik/ | c86192 & v/^MikroTik/"),
    ("ip-телефон yealink", "точный", "c84772 & v/^Yealink/"),
    ("веб-камера logitech", "точный", "c89623 & v/^Logitech/"),
    ("принтер hp laserjet", "точный", "c93995 & n/LaserJet/"),
    ("принтер kyocera", "точный", "c93995 & v/^Kyocera/"),
    ("флешка 64gb", "точный", "c90395 & n/64\\s?GB/i"),

    # --- общие: класс товара ----------------------------------------------------------------------
    ("операционная система", "общий", "c2052"),
    ("российская операционная система", "общий", "c222320"),
    ("офисный пакет", "общий", "c1145 | c222323"),
    ("графический редактор", "общий", "c241"),
    ("редактор pdf", "общий", "c8 & n/PDF/ | c719 & n/PDF/"),
    ("архиватор", "общий", "c717"),
    ("резервное копирование", "общий", "c1033"),
    ("восстановление данных", "общий", "c5922"),
    ("видеоредактор", "общий", "c495"),
    ("аудиоредактор", "общий", "c527"),
    ("распознавание текста", "общий", "c6"),
    ("геоинформационные системы", "общий", "c5674"),
    ("субд", "общий", "c710 | c402838"),
    ("crm", "общий", "c3101"),
    ("электронный документооборот", "общий", "c8983"),
    ("межсетевой экран", "общий", "c233731 | n/межсетев\\w* экран/i"),
    ("виртуализация", "общий", "c2500 | c222321"),
    ("удаленный доступ", "общий", "c327028"),
    ("антивирус", "общий", "c650 | c3775 | c629"),
    ("антивирус для дома", "общий", "c3775"),
    ("антивирус для офиса", "общий", "c652 & n/Small Office|Small Business/i", "c650"),
    ("почтовый клиент", "общий", "c1267"),
    ("почтовый сервер", "общий", "n/(?:Mail|Messaging) Server/i | v/^MDaemon/"),
    ("сервер", "общий", "c86562"),
    ("сетевое хранилище", "общий", "c98190"),
    ("монитор", "общий", "c80843"),
    ("клавиатура", "общий", "c82833 & n/клавиатура/i"),
    ("мышь", "общий", "c82833 & n/мышь/i"),
    ("материнская плата", "общий", "c75936"),
    ("видеокарта", "общий", "c77963"),
    ("блок питания", "общий", "c74887"),
    ("оперативная память", "общий", "c76963"),
    ("жесткий диск", "общий", "c78997"),
    ("источник бесперебойного питания", "общий", "c82080"),
    ("сетевой фильтр", "общий", "c82661"),
    ("наушники", "общий", "c88831"),
    ("веб-камера", "общий", "c89623"),
    ("док-станция", "общий", "c84382"),
    ("флешка", "общий", "c90395"),
    ("карта памяти", "общий", "c90813"),
    ("принтер", "общий", "c93995 & !n/МФУ/", "c93995 & n/МФУ/"),
    ("мфу", "общий", "c93995 & n/МФУ/i"),
    ("шредер", "общий", "c97732"),
    ("ламинатор", "общий", "c97635"),
    ("ip-камера", "общий", "c98673"),
    ("коммутатор", "общий", "c85741"),
    ("роутер", "общий", "c85353 | c86192"),
    ("точка доступа", "общий", "c86348"),
    ("ip-телефон", "общий", "c84772"),
    ("сканер штрих-кода", "общий", "c91872"),
    ("терминал сбора данных", "общий", "c91840"),
    ("дрель", "общий", "c269373"),
    ("шуруповерт", "общий", "c269802"),
    ("компьютерное кресло", "общий", "c137214 & n/кресло/i"),
    ("телевизор", "общий", "c92427"),

    # --- с брендом ---------------------------------------------------------------------------------
    ("kaspersky", "бренд", "v/Касперского/"),
    ("adobe photoshop", "бренд", "n/Photoshop (?:CC|Pro)/", "n/Photoshop Elements/"),
    ("microsoft office", "бренд", MS + " & n/Office/", "c1145"),
    ("microsoft windows", "бренд", MS + " & n/Windows/"),
    ("антивирус касперского", "бренд", "v/Касперского/ & c3775", "v/Касперского/"),
    ("антивирус dr web", "бренд", "v/Доктор Веб/ & c3775 | v/Доктор Веб/ & n/Security Space/", "v/Доктор Веб/"),
    ("ноутбук hp", "бренд", "c70824 & v/^HP/"),
    ("corel", "бренд", "v/^Corel/"),
    ("zoho", "бренд", "v/^Zoho/"),
    ("positive technologies", "бренд", "v/^Positive Technologies/"),
    ("1с", "бренд", "v/^1С-Битрикс/"),

    # --- жаргон ------------------------------------------------------------------------------------
    ("антивирь", "жаргон", "c650 | c3775 | c629"),
    ("винда", "жаргон", "c2050"),
    ("офис", "жаргон", "c1145 | c222323"),
    ("видюха", "жаргон", "c77963"),
    ("эксель", "жаргон", MS + " & n/Excel/", "c26650"),
    ("ворд", "жаргон", MS + " & n/\\bWord\\b/"),
    ("питон", "жаргон", "n/Python/"),
    ("материнка", "жаргон", "c75936"),
    ("оперативка", "жаргон", "c76963"),
    ("винчестер", "жаргон", "c78997"),
    ("вебка", "жаргон", "c89623"),

    # --- с опечатками: наследуют разметку базового запроса -----------------------------------------
    ("kasprskey", "опечатка", "", "", "", "kaspersky"),
    ("anitvirus", "опечатка", "", "", "", "антивирус"),
    ("windwos 11 pro", "опечатка", "", "", "", "windows 11 pro"),
    ("adobe photosop", "опечатка", "", "", "", "adobe photoshop"),
    ("archicadd", "опечатка", "", "", "", "archicad"),
    ("camtasa", "опечатка", "", "", "", "camtasia"),
    ("nanocadd", "опечатка", "", "", "", "nanocad 26"),
    ("secretnet", "опечатка", "", "", "", "secret net studio"),
    ("corel draw", "опечатка", "", "", "", "coreldraw graphics suite"),
    ("антвирус", "опечатка", "", "", "", "антивирус"),
    ("антивирус касперсково", "опечатка", "", "", "", "антивирус касперского"),
    ("операционная систма", "опечатка", "", "", "", "операционная система"),
    ("резервное копированиее", "опечатка", "", "", "", "резервное копирование"),
    ("материнская плта", "опечатка", "", "", "", "материнская плата"),
    ("источник бесперебойного питаня", "опечатка", "", "", "", "источник бесперебойного питания"),
    ("комутатор", "опечатка", "", "", "", "коммутатор"),
    ("клавитура", "опечатка", "", "", "", "клавиатура"),
    ("ноутбук lenovoo", "опечатка", "", "", "", "ноутбук lenovo"),

    # --- неправильная раскладка: запрос набран в другой раскладке, наследует разметку ---------------
    *[(switch_layout(base), "раскладка", "", "", "", base) for base in (
        "kaspersky", "anydesk", "archicad", "camtasia", "битрикс24", "монитор",
        "резервное копирование", "материнская плата", "веб-камера", "наушники")],

    # --- транслит ----------------------------------------------------------------------------------
    ("линукс", "транслит", "c5184 | v/^Linux Center/"),
    ("астра линукс", "транслит", "", "", "", "astra linux"),
    ("касперски", "транслит", "", "", "", "kaspersky"),
    ("виндовс 11 про", "транслит", "", "", "", "windows 11 pro"),
    ("майкрософт офис", "транслит", "", "", "", "microsoft office"),
    ("адоб фотошоп", "транслит", "", "", "", "adobe photoshop"),
    ("корел драв", "транслит", "", "", "", "coreldraw graphics suite"),
    ("мдаемон", "транслит", "", "", "", "mdaemon"),
    ("постгрес", "транслит", "", "", "", "postgres pro"),

    # --- с ценой ----------------------------------------------------------------------------------
    ("ноутбук до 80000", "цена", "c70824", "", 80000),
    ("монитор до 15000", "цена", "c80843", "", 15000),
    ("мышь до 1000", "цена", "c82833 & n/мышь/i", "", 1000),
    ("клавиатура до 2000", "цена", "c82833 & n/клавиатура/i", "", 2000),
    ("наушники до 5000", "цена", "c88831", "", 5000),
    ("ибп до 10000", "цена", "c82080", "", 10000),
    ("флешка до 1000", "цена", "c90395", "", 1000),
    ("роутер до 5000", "цена", "c85353 | c86192", "", 5000),
    ("вебкамера до 5000", "цена", "c89623", "", 5000),
    ("кресло до 10000", "цена", "c137214 & n/кресло/i", "", 10000),
    ("windows 11 pro цена", "цена", "", "", "", "windows 11 pro"),
    ("купить антивирус для офиса недорого", "цена", "", "", "", "антивирус для офиса"),
]

COLUMNS = ["query", "type", "targets", "related", "max_price", "split", "source", "base"]
GOLD = [tuple(row) + ("",) * (6 - len(row)) for row in GOLD]   # пропущенные поля в конце строки = «нет»


def resolve(expression, products, categories):
    """Правило релевантности -> булева маска товаров."""
    import functools

    children = categories.dropna(subset=["parent_id"]).groupby("parent_id")["id"].apply(list).to_dict()

    @functools.lru_cache(maxsize=None)
    def atom(part):
        if m := re.fullmatch(r"g(\d+)", part):
            return (products["group_id"].fillna(-products["id"]) == int(m.group(1))).to_numpy()
        if m := re.fullmatch(r"c(\d+)", part):
            ids, queue = set(), [int(m.group(1))]      # категория вместе с подкатегориями
            while queue:
                node = queue.pop()
                if node not in ids:
                    ids.add(node)
                    queue.extend(children.get(node, ()))
            return products["category_id"].isin(ids).to_numpy()
        if m := re.fullmatch(r"([nv])/(.*)/(i?)", part):
            column = products["name"] if m.group(1) == "n" else products["vendor"]
            return column.str.contains(m.group(2), case=m.group(3) != "i", regex=True).to_numpy()
        raise ValueError(f"не понимаю правило релевантности: {part!r}")

    total = None
    for union in expression.split(" | "):
        mask = None
        for part in union.split(" & "):
            part = part.strip()
            piece = ~atom(part[1:]) if part.startswith("!") else atom(part)   # «!правило» — всё кроме
            mask = piece if mask is None else mask & piece
        total = mask if total is None else total | mask
    return total


def build(products, categories, real_xlsx=None, log=print):
    """Собирает золотой набор; наследует разметку от базового запроса, проверяет правила."""
    by_query = {row[0]: row for row in GOLD}
    rows, seen_types = [], {}
    for query, kind, targets, related, max_price, base in GOLD:
        if base:  # у производных запросов та же разметка, что у базового
            targets, related, max_price = by_query[base][2], by_query[base][3], by_query[base][4] or max_price
        seen_types[kind] = seen_types.get(kind, 0) + 1
        source = "реальный" if kind == "реальный" else "llm"
        split = "test" if kind == "реальный" else ("dev" if seen_types[kind] % 2 else "test")
        rows.append(dict(query=query, type=kind, targets=targets, related=related, max_price=max_price,
                         split=split, source=source, base=base))

    frame = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("query")
    bad = _check(frame, products, categories, log)
    if real_xlsx is not None:
        _check_real(frame, real_xlsx, log)
    if bad:
        raise SystemExit(f"в золотом наборе {bad} запросов без релевантных товаров")
    return frame


def _check(frame, products, categories, log):
    bad = 0
    for _, row in frame.iterrows():
        counts = []
        for column in ("targets", "related"):
            mask = resolve(row[column], products, categories) if row[column] else None
            if mask is not None and row["max_price"]:
                mask = mask & (products["price"] > 0) & (products["price"] <= float(row["max_price"]))
            groups = products["group_id"].fillna(-products["id"])[mask].nunique() if mask is not None else 0
            counts.append(groups)
            if column == "targets" and groups == 0:
                bad += 1
                log(f"  ПУСТО: {row['query']!r}: {row['targets']}")
        log("  %-38s %-9s групп: точных %5d, близких %5d" % (row["query"][:38], row["type"], counts[0], counts[1]))
    return bad


def _check_real(frame, real_xlsx, log):
    """Сверяет реальные запросы с файлом организаторов (первый столбец, без шапки)."""
    real = pd.read_excel(real_xlsx, header=None)
    queries = [str(value).strip() for value in real.iloc[1:, 0].dropna()]
    mine = set(frame[frame["type"] == "реальный"]["query"].str.lower())
    missing = [query for query in queries if query.lower() not in mine]
    if missing:
        raise SystemExit(f"в золотом наборе нет реальных запросов из файла: {missing}")
    log(f"Реальные запросы сверены с файлом: {len(queries)} из {len(queries)}")


def save(frame, path=None):
    path = Path(path) if path else config.GOLD
    frame.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
    return path


def main(argv=None):
    from .parse import load
    products, categories = load()
    frame = build(products, categories, config.REAL_QUERIES_XLSX if config.REAL_QUERIES_XLSX.exists() else None)
    path = save(frame)
    print(f"Записано {len(frame)} запросов: {path}")
    print(frame["type"].value_counts().to_string())


if __name__ == "__main__":
    main()
