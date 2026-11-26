"""Этап 2. Нормализация и токенизация.

Здесь всё, что превращает текст в термы — одинаково для товаров и для запросов:

    Tokenizer      — текст -> термы (регистр, чужие буквы в слове, слитное написание,
                     составные артикулы, леммы, стоп-слова)
    Vocabulary     — словарь каталога; по нему запрос сверяется с тем, что реально есть
    QueryExpander  — термы запроса -> взвешенные альтернативы (синонимы, неправильная
                     раскладка, транслит брендов, опечатки, слипшиеся слова)

Проверка на словаре каталога показала, что pymorphy3 не знает заметную часть ИТ-лексики
(«виртуализация», «бэкап») и у неизвестных слов угадывает лемму не всегда верно:
«мдаемон» -> «мдаемона», «скзи» -> «скзь». Поэтому по умолчанию лемма добавляется
к исходной форме, а не заменяет её.
"""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .parse import clean_text

# «Слово» — буквы/цифры, склеенные изнутри дефисами, точками, слэшами, плюсами и подчёркиваниями:
# RTX-4070, 4.0, C++, IEC-60320-C13. Хвостовые знаки препинания («мес.») не подхватываются.
COMPOUND_TOKEN_RE = re.compile(r"\w+(?:[-.+/_]\w+)*[+#]*")
WORD_RE = re.compile(r"\w+")
COMPOUND_SPLIT_RE = re.compile(r"[-.+/_]")
COMPOUND_SPLIT_WITH_SEP_RE = re.compile(r"([-.+/_])")
CYRILLIC_WORD_RE = re.compile(r"[а-яё]+$")
LATIN_WORD_RE = re.compile(r"[a-z]+$")

# camelCase: «КриптоПро» -> Крипто|Про, «AnyDesk» -> Any|Desk, «ABBYYFineReader» -> ABBYY|FineReader
_CAMEL_ACRONYM = re.compile(r"^([А-ЯЁA-Z]+?)([А-ЯЁA-Z][а-яёa-z])")
_CAMEL_BOUNDARY = re.compile(r"(?<=[а-яёa-z])(?=[А-ЯЁA-Z])")

# Буквы, которые в кириллице и латинице выглядят одинаково. Ими «загрязнены» названия в фиде:
# «Компaс» (латинская a), «Сontent» (кириллическая С), «1С-Битрикc» (латинская c).
_HOMOGLYPH_PAIRS = "aа cс eе hн kк mм oо pр tт xх yу AА BВ CС EЕ HН KК MМ OО PР TТ XХ YУ".split()
_LAT2CYR = {ord(latin): cyrillic for latin, cyrillic in _HOMOGLYPH_PAIRS}
_CYR2LAT = {ord(cyrillic): latin for latin, cyrillic in _HOMOGLYPH_PAIRS}
_SCRIPT_BOUNDARY = re.compile(r"(?<=[А-Яа-яЁё])(?=[A-Za-z])|(?<=[A-Za-z])(?=[А-Яа-яЁё])")

# Транслитерация: основной вариант плюс частые альтернативы (й -> y/j, ф -> f/ph и т.п.)
_RU2EN = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}
_RU2EN_ALT = {
    "в": ("w",), "е": ("ye",), "ё": ("yo",), "з": ("s",), "и": ("e",), "й": ("j", "i"), "к": ("c",),
    "с": ("c",), "у": ("oo",), "ф": ("ph",), "х": ("h", "x"), "ц": ("c",), "ы": ("i",),
    "ю": ("u", "iu"), "я": ("ia", "a"),
}
_EN2RU = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и",
    "j": "й", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
    "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс", "y": "ы", "z": "з",
}
_EN2RU_ALT = {
    "a": ("э",), "c": ("с",), "e": ("и", "э"), "g": ("дж",), "h": ("г",), "i": ("ы", "ай"),
    "j": ("ж",), "s": ("з",), "u": ("ю",), "w": ("у",), "x": ("з",), "y": ("й", "и", "ай"),
}

# Клавиатурные раскладки: одна и та же клавиша в английской и русской раскладках.
EN_TO_RU = str.maketrans("qwertyuiop[]asdfghjkl;'zxcvbnm,./`", "йцукенгшщзхъфывапролджэячсмитьбю.ё")
RU_TO_EN = str.maketrans("йцукенгшщзхъфывапролджэячсмитьбю.ё", "qwertyuiop[]asdfghjkl;'zxcvbnm,./`")

# Стоп-слова: служебные слова и слова-«пустышки» запросов («купить», «цена», «стоимость»).
# «по» не включено: «ПО» — это программное обеспечение. А «про» включено: это и предлог, и
# транслит «Pro» из «Windows 11 Pro», а «КриптоПро» находится по цельному слову и «крипто».
# Из английских оставлены только однозначные предлоги: «it» и «is» в каталоге бывают аббревиатурами.
STOP_WORDS = frozenset("""
без более буду будет будут будто бы был была были было быть в вам вас весь во вообще вот
все всё всего всей всеми всех вся вы где да даже для до другой другое другого его ее её ей
ему если есть еще ещё же за и из или им их к каждый какая какой когда ко который которая
которого котором которые которых кто ли либо лишь любой меня мне мы на над нам нас наш не
него нет ни никто но нибудь нужно о об он она они оно от очень перед под при с сам свой
свое своё своя свои со так также такой там те тебе тем ты у уж уже хотя чего чем через что
чтобы эта эти этим это этого этой этом этот эту я про
a an and at by for from in of on or the to with
акция купить доставка дешевле дешево заказать заказ найти недорого опт продажа продать
прайс розница руб рубль рубля рублей скидка тыс тысяч цена
""".split())


class Lemmatizer:
    """Леммы русских слов с кешем. Латиница и токены с цифрами не лемматизируются."""

    def __init__(self):
        import pymorphy3  # словарь грузится почти секунду, поэтому импорт ленивый
        self._morph = pymorphy3.MorphAnalyzer()
        self._cache = {}

    def lemma(self, token):
        result = self._cache.get(token)
        if result is None:
            result = self._morph.parse(token)[0].normal_form
            self._cache[token] = result
        return result


def camel_split(piece):
    """Разрезает слитное написание по заглавным буквам: «КриптоПро» -> ["Крипто", "Про"],
    «AnyDesk» -> ["Any", "Desk"], «ABBYYFineReader» -> ["ABBYY", "Fine", "Reader"]."""
    acronym = _CAMEL_ACRONYM.match(piece)
    if acronym:
        return [acronym.group(1)] + camel_split(piece[acronym.start(2):])
    parts = _CAMEL_BOUNDARY.split(piece)
    if len(parts) >= 2 and len(parts[-1]) <= 2 and parts[-1].isupper():
        return parts[:-2] + [parts[-2] + parts[-1]]   # «linuX», «astRA»: хвост — не новое слово
    return parts


def _is_cyr(ch):
    return "А" <= ch <= "я" or ch in "Ёё"


def _is_lat(ch):
    return "A" <= ch <= "Z" or "a" <= ch <= "z"


def unify_script(piece):
    """Приводит слово без разделителей к одному алфавиту.

    «Компaс» -> «Компас» (случайные чужие буквы заменяются на похожие своей раскладки),
    «УправлениеVLAN» -> «Управление» + «VLAN» (слившиеся слова режем по границе алфавитов)."""
    cyr = {i for i, ch in enumerate(piece) if _is_cyr(ch)}
    lat = {i for i, ch in enumerate(piece) if _is_lat(ch)}
    if not cyr or not lat:
        return (piece,)
    minority, majority, table = (lat, cyr, _LAT2CYR) if len(lat) < len(cyr) else (cyr, lat, _CYR2LAT)
    inside_word = all(i - 1 in majority or i + 1 in majority for i in minority)
    scattered = max(minority) - min(minority) + 1 != len(minority)  # чужие буквы не подряд
    replaceable = (
        inside_word
        and all(ord(piece[i]) in table for i in minority)
        and (len(minority) == 1 or scattered or 2 * len(minority) <= len(majority))
    )
    if replaceable:
        return (piece.translate(table),)
    parts = tuple(part for part in _SCRIPT_BOUNDARY.split(piece) if part)
    return parts if any(len(p) > 1 for p in parts) else (piece,)


@dataclass(frozen=True)
class TokenizerConfig:
    """Переключатели нормализации. Каждый можно выключить, чтобы померить его вклад."""
    lemmatize: str = "both"      # none | lemma | both — не лемматизировать / заменять / добавлять лемму
    stop_words: bool = True
    camel_split: bool = True     # MaxPatrol -> max + patrol
    compound_parts: bool = True  # RTX-4070 -> rtx + 4070
    unify_script: bool = True    # Компaс -> компас, УправлениеVLAN -> управление + vlan
    min_len: int = 2             # отбрасывать однобуквенные токены

    @classmethod
    def naive(cls):
        """Минимум из плана: нижний регистр и резка по \\w+."""
        return cls(lemmatize="none", stop_words=False, camel_split=False,
                   compound_parts=False, unify_script=False, min_len=1)

    @property
    def name(self):
        """Краткое имя конфигурации — для папок с индексами и таблицы экспериментов."""
        if self == TokenizerConfig():
            return "full"
        if self == TokenizerConfig.naive():
            return "naive"
        flags = "".join(label for label, on in (
            ("lem" + self.lemmatize, True), ("+stop", self.stop_words), ("+camel", self.camel_split),
            ("+parts", self.compound_parts), ("+script", self.unify_script)) if on)
        return flags if self.min_len == 2 else f"{flags}+len{self.min_len}"


class Tokenizer:
    def __init__(self, config=None):
        self.config = config or TokenizerConfig()
        self._raw_re = COMPOUND_TOKEN_RE if self.config.compound_parts else WORD_RE
        self._lemmatizer = None
        self._cache = {}  # исходное слово -> термы; слов немного, а встречаются они многократно

    def forms(self, text):
        """Поверхностные формы в порядке следования: нижний регистр, слова разобраны."""
        return [form for _, pieces in self.words(text) for form in pieces]

    def words(self, text):
        """Слова текста в порядке следования: [(исходное слово, его формы)]."""
        return [(raw, self._forms_of_raw(raw)) for raw in self._raw_re.findall(text)]

    def count(self, text):
        """Текст -> {терм: частота}."""
        counter = Counter()
        for raw, repeats in Counter(self._raw_re.findall(text)).items():
            for term in self._terms_of_raw(raw):
                counter[term] += repeats
        return counter

    def tokenize(self, text):
        """Текст -> термы без повторов (порядок не гарантируется)."""
        return list(self.count(text))

    def canonical(self, word):
        """Лемма простого слова, а если её нет — само слово; None для пустого и стоп-слова.

        В индексе у каждого слова есть и форма, и лемма, поэтому леммы достаточно, чтобы найти
        все тексты с любой формой этого слова: «офисе» и «офисом» ведут к «офис»."""
        if len(self._forms_of_raw(word)) != 1:
            return word
        terms = self._terms_of_raw(word)
        return terms[-1] if terms else None

    def _lemma(self, form):
        if self.config.lemmatize == "none" or not CYRILLIC_WORD_RE.fullmatch(form):
            return form
        if self._lemmatizer is None:
            self._lemmatizer = Lemmatizer()
        return self._lemmatizer.lemma(form)

    def _forms_of_raw(self, raw):
        """Одно исходное слово -> формы: целиком, по частям, по слитным кускам."""
        cfg = self.config
        words, separators = [raw], []
        if cfg.compound_parts:
            # re.split с захватом чередует части и разделители: ["rtx", "-", "4070"]
            chunks = COMPOUND_SPLIT_WITH_SEP_RE.split(raw)
            if len(chunks) > 1 and all(chunks[0::2]):  # у «C++» части пустые — это не составной артикул
                words, separators = chunks[0::2], chunks[1::2]
        pieces_of = [unify_script(word) if cfg.unify_script else (word,) for word in words]

        forms = []
        if len(words) > 1:
            # артикул целиком: rtx-4070; чужие буквы в частях заменены на свои
            whole = ""
            for index, (word, pieces) in enumerate(zip(words, pieces_of)):
                whole += pieces[0] if len(pieces) == 1 else word
                if index < len(separators):
                    whole += separators[index]
            forms.append(whole.lower())
        for pieces in pieces_of:  # и по частям: rtx, 4070
            for piece in pieces:
                forms.append(piece.lower())
                subs = camel_split(piece) if cfg.camel_split else [piece]
                if len(subs) > 1:
                    forms.extend(sub.lower() for sub in subs)
        return forms

    def _terms_of_raw(self, raw):
        terms = self._cache.get(raw)
        if terms is None:
            cfg = self.config
            terms = []
            for form in self._forms_of_raw(raw):
                if len(form) < cfg.min_len:
                    continue
                normal = self._lemma(form)
                if cfg.stop_words and (form in STOP_WORDS or normal in STOP_WORDS):
                    continue
                if cfg.lemmatize == "lemma":
                    terms.append(normal)
                else:
                    terms.append(form)
                    if normal != form:
                        terms.append(normal)
            terms = tuple(terms)
            self._cache[raw] = terms
        return terms


# --- неправильная раскладка, транслит, опечатки ------------------------------------------
def split_alnum(token):
    """«rtx4070» -> ["rtx", "4070"]: режем по границе букв и цифр."""
    return [part for part in re.findall(r"\d+|\D+", token) if part]


def switch_layout(text):
    """Переключает раскладку всех букв текста: «фтнвуыл» -> «anydesk», «vjybnjh» -> «монитор».

    None, если буквы не из одного алфавита или букв нет."""
    has_cyr = any(_is_cyr(ch) for ch in text)
    has_lat = any(_is_lat(ch) for ch in text)
    if has_cyr == has_lat:
        return None
    return text.translate(RU_TO_EN if has_cyr else EN_TO_RU)


def transliterate(token, table, alternatives):
    """Транслитерирует слово: основной вариант плюс по одному варианту на каждую альтернативу."""
    if not all(ch in table for ch in token):
        return []
    base = [table[ch] for ch in token]
    variants = ["".join(base)]
    for pos, ch in enumerate(token):
        for alt in alternatives.get(ch, ()):
            variants.append("".join(base[:pos]) + alt + "".join(base[pos + 1:]))
    return list(dict.fromkeys(variant for variant in variants if variant))


def to_latin(token):
    return transliterate(token, _RU2EN, _RU2EN_ALT)


def to_cyrillic(token):
    return transliterate(token, _EN2RU, _EN2RU_ALT)


def edit_distance(a, b, limit):
    """Расстояние Дамерау-Левенштейна с ранним выходом; если больше limit — возвращает limit + 1."""
    len_a, len_b = len(a), len(b)
    if abs(len_a - len_b) > limit:
        return limit + 1
    prev2 = None
    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        cur = [i] + [0] * len_b
        best = i
        for j in range(1, len_b + 1):
            value = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                value = min(value, prev2[j - 2] + 1)  # перестановка соседних букв
            cur[j] = value
            best = min(best, value)
        if best > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[len_b]


def typo_limit(word):
    """Сколько правок допустимо в опечатке: одна для слов до 8 букв, две — для длинных."""
    return 2 if len(word) >= 9 else 1 if len(word) >= 4 else 0


# --- ограничение по цене в запросе -------------------------------------------------------
_PRICE_RE = re.compile(
    r"(?<!\w)(?:до|не\s+дороже|не\s+больше|дешевле|меньше|менее|<)\s*"
    r"(\d[\d\s]{0,9})\s*(тысяч|тыс\.?|рублей|рубля|руб\.?|р\.?|к|k)?(?![а-яёa-z])",
    re.IGNORECASE,
)


def parse_price_constraint(text):
    """Выделяет ограничение по цене: «ноутбук до 50000 руб» -> («ноутбук», 50000).

    Числа меньше 1000 ценой не считаются: «до 5 пользователей» — это количество."""
    match = _PRICE_RE.search(text)
    if not match:
        return text, None
    amount = int(re.sub(r"\D", "", match.group(1)))
    if match.group(2) and match.group(2)[0].lower() in "ктk":  # тыс / к / k
        amount *= 1000
    if amount < 1000:
        return text, None
    return (text[:match.start()] + " " + text[match.end():]).strip(), amount


# --- словарь каталога --------------------------------------------------------------------
def _letter_bits(word):
    """Битовая маска входящих в слово букв: по биту на букву кириллицы (0..32) или латиницы (33..58)."""
    bits = 0
    for ch in set(word):
        code = ord(ch)
        bit = code - 0x430 if code >= 0x430 else 33 + code - ord("a")
        bits |= 1 << bit
    return bits


class _FuzzyWords:
    """Слова одного алфавита с индексом для поиска похожих."""

    def __init__(self, words, df):
        self.words = words
        self.df = np.asarray(df, dtype=np.int64)
        self.lengths = np.asarray([len(word) for word in words])
        self.masks = np.asarray([_letter_bits(word) for word in words], dtype=np.uint64)

    def search(self, word, limit):
        if limit < 0:
            return []
        # каждая правка меняет набор букв не более чем на один, поэтому различающиеся буквы — это отсев
        letters_diff = np.bitwise_count(np.bitwise_xor(self.masks, np.uint64(_letter_bits(word))))
        near = np.flatnonzero((letters_diff <= 2 * limit) & (abs(self.lengths - len(word)) <= limit))
        found = []
        for index in near:
            distance = edit_distance(word, self.words[index], limit)
            if distance <= limit:
                found.append((distance, -int(self.df[index]), self.words[index]))
        found.sort()  # сначала ближайшие, при равенстве — более частые
        return [(term, distance) for distance, _, term in found]


class Vocabulary:
    """Словарь индекса: частоты термов и поиск похожих слов (для опечаток и транслита)."""

    def __init__(self, terms, df, min_df=2, n_docs=None):
        self.df = dict(zip(terms, (int(value) for value in df)))
        self.n_docs = n_docs
        self._fuzzy = {}
        for script, pattern in (("cyr", CYRILLIC_WORD_RE), ("lat", LATIN_WORD_RE)):
            words = [term for term in terms if len(term) >= 4 and pattern.fullmatch(term) and self.df[term] >= min_df]
            self._fuzzy[script] = _FuzzyWords(words, [self.df[term] for term in words])

    def freq(self, term):
        return self.df.get(term, 0)

    def idf(self, term):
        """Неотрицательный idf терма по всему каталогу; None, если число товаров неизвестно."""
        if not self.n_docs:
            return None
        return float(np.log(1 + (self.n_docs - self.freq(term) + 0.5) / (self.freq(term) + 0.5)))

    def similar(self, term, limit):
        """Похожие термы того же алфавита: [(терм, расстояние)], начиная с точного совпадения."""
        found = [(term, 0)] if self.freq(term) else []
        script = "cyr" if CYRILLIC_WORD_RE.fullmatch(term) else "lat" if LATIN_WORD_RE.fullmatch(term) else None
        if script:
            found += [(other, distance) for other, distance in self._fuzzy[script].search(term, limit) if other != term]
        return found


# --- синонимы ---------------------------------------------------------------------------
class Synonyms:
    """Синонимы из CSV.

    «a = b = c» — группа равнозначных слов. «a -> b» — жаргон раскрывается в каноническое
    написание, но не наоборот. Слева всегда одно слово, справа может быть фраза."""

    def __init__(self):
        self._targets = {}  # слово (форма или лемма) -> {кортеж термов фразы-синонима}

    @classmethod
    def load(cls, tokenizer, path):
        synonyms = cls()
        for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.split("#")[0].strip()
            if not line:
                continue
            if "->" in line:
                alias, targets = line.split("->", 1)
                synonyms.add([alias] + targets.split("="), tokenizer, line_number, symmetric=False)
            else:
                synonyms.add(line.split("="), tokenizer, line_number)
        return synonyms

    def add(self, members, tokenizer, line_number=0, symmetric=True):
        parsed = [(member.strip(), tokenizer.words(member.strip()), tuple(tokenizer.tokenize(member)))
                  for member in members]
        for index in range(len(parsed)) if symmetric else range(1):  # после «->» жаргон — только первое слово
            member, words, tokens = parsed[index]
            if len(words) != 1 or not tokens:
                raise ValueError(f"строка {line_number}: синоним должен быть одним словом — {member!r}")
            for word in set(tokens):  # форма и лемма — оба ключа
                for other, (_, _, target) in enumerate(parsed):
                    if other != index and target:
                        self._targets.setdefault(word, set()).add(target)

    def targets(self, word):
        return self._targets.get(word, ())


# --- расширение запроса -----------------------------------------------------------------
ORIGINAL = ("term", "split", "layout", "typo")   # альтернативы, которые заменяют само слово запроса


@dataclass(frozen=True)
class Alternative:
    """Один вариант части запроса.

    terms  — термы; у фразы несколько, и засчитывается она только если в товаре найдены все;
    weight — вес в сумме оценок;
    cap    — потолок idf: расширение известного слова не может весить больше самого слова;
    counts — альтернатива заменяет слово запроса и участвует в доле найденных слов."""
    terms: tuple
    weight: float
    kind: str  # term | merge | split | layout | typo | translit | synonym
    counts: bool = True
    cap: float = None


@dataclass
class QueryExpander:
    """Превращает запрос в набор взвешенных альтернатив и проверяет каждую по словарю каталога."""
    vocabulary: Vocabulary
    tokenizer: Tokenizer
    synonyms: Synonyms = None
    layout: bool = True       # неправильная раскладка: фтнвуыл -> anydesk
    translit: bool = True     # транслит брендов: касперский -> kaspersky
    typos: bool = True        # опечатки в словах, которых нет в каталоге
    merge: bool = True        # слипшиеся/раздельные написания: крипто про -> криптопро
    expansion_weight: float = 0.5  # вес синонима/транслита, когда само слово в каталоге есть

    def __post_init__(self):
        if self.synonyms is None:
            self.synonyms = Synonyms()

    def support(self, text):
        """Сколько разных слов текста каталог знает: по этому решаем, та ли раскладка у запроса."""
        known = set()
        for form in self.tokenizer.forms(text):
            term = self.tokenizer.canonical(form) or form
            if len(form) >= 2 and self.vocabulary.freq(term):
                known.add(form)
        return len(known)

    def expand(self, query):
        """Запрос -> список альтернатив; термы каждой присутствуют в индексе."""
        vocab, tokenizer = self.vocabulary, self.tokenizer
        text = clean_text(query)

        if self.layout:  # весь запрос набран в другой раскладке: «,bnhbrc24» -> «битрикс24»
            switched = switch_layout(text)
            if switched and switched != text and self.support(switched) > self.support(text):
                text = switched

        alternatives = {}  # кортеж термов -> альтернатива

        def add(terms, weight, kind, cap=None, counts=None):
            terms = tuple(tokenizer.canonical(term) or term for term in terms)
            if all(vocab.freq(term) for term in terms):
                current = alternatives.get(terms)
                counts = kind in ORIGINAL if counts is None else counts
                if current is None or current.weight < weight:
                    alternatives[terms] = Alternative(terms, weight, kind, counts, cap)

        words = tokenizer.words(text)
        forms = [form for _, pieces in words for form in pieces]
        for form in dict.fromkeys(forms):  # сами слова запроса
            if tokenizer.canonical(form) is not None:
                add((form,), 1.0, "term")

        if self.merge:  # «крипто про» -> «криптопро», «max patrol» -> «maxpatrol»; только между словами
            for (_, left_forms), (_, right_forms) in zip(words, words[1:]):
                for left in left_forms:
                    for right in right_forms:
                        for joined in (left + right, left + "-" + right):
                            if (joined,) not in alternatives:
                                add((joined,), 1.0, "merge", counts=False)

        surface = [form for form in dict.fromkeys(forms) if len(form) >= 3 and tokenizer.canonical(form) is not None]
        for form in surface:
            original = next((term for term in tokenizer.tokenize(form) if vocab.freq(term)), None)
            known = original is not None
            weight = self.expansion_weight if known else 1.0
            cap = vocab.idf(original) if known else None   # расширение не должно весить больше слова
            is_word = bool(CYRILLIC_WORD_RE.fullmatch(form) or LATIN_WORD_RE.fullmatch(form))

            pieces = split_alnum(form)  # слипшиеся буквы и цифры: rtx4070 -> rtx + 4070
            if len(pieces) > 1 and all(vocab.freq(piece) for piece in pieces):
                for piece in pieces:
                    add((piece,), weight, "split", cap)

            if self.layout and not known:  # неверная раскладка в одном слове: верим введённому, если оно есть
                switched = switch_layout(form)
                if switched and switched != form:
                    add((switched,), 1.0, "layout")

            for word in set(tokenizer.tokenize(form)):  # словарь синонимов
                for phrase in self.synonyms.targets(word):
                    add(phrase, weight, "synonym", cap, counts=not known)

            if not is_word:
                continue
            hits = []
            if self.typos and not known:  # опечатка в слове, которого нет в каталоге
                hits = [hit for hit in _nearest(vocab.similar(form, typo_limit(form))) if hit[0][0] == form[0]]
                for candidate, _ in hits:
                    add((candidate,), 1.0, "typo")
            if self.merge and not known and not hits:  # «secretnet» -> secret + net
                for cut in range(3, len(form) - 2):
                    if vocab.freq(form[:cut]) and vocab.freq(form[cut:]):
                        add((form[:cut],), 1.0, "split")
                        add((form[cut:],), 1.0, "split")
            # бренд другим алфавитом; одну правку допускаем только в длинных словах, иначе
            # «линукс» находит «links», а «сервер» — «serve» и «servers»
            if self.translit and len(form) >= 5 and (not hits or _is_cyr(form[0])):
                variants = to_latin(form) if _is_cyr(form[0]) else to_cyrillic(form)
                hits = [hit for variant in variants for hit in vocab.similar(variant, 1 if len(variant) >= 8 else 0)]
                for candidate, _ in hits[:4]:  # все совпадения: и «-ски», и «-ский»
                    add((candidate,), weight, "translit", cap, counts=not known)
        return list(alternatives.values())


def _nearest(hits, limit=3):
    """Самые близкие совпадения: только с минимальным расстоянием, не больше limit штук."""
    if not hits:
        return []
    best = min(distance for _, distance in hits)
    return [hit for hit in hits if hit[1] == best][:limit]
