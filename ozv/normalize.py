"""Russian text normalization and sentence-aware chunking for Silero TTS."""

from __future__ import annotations

import re

_UNITS_MASC = (
    "",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_UNITS_FEM = (
    "",
    "одна",
    "две",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_TEENS = (
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
)
_TENS = (
    "",
    "",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
)
_HUNDREDS = (
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
)

# (feminine?, singular, few (2-4), many (0, 5+))
_SCALES: tuple[tuple[bool, str, str, str], ...] = (
    (False, "", "", ""),
    (True, "тысяча", "тысячи", "тысяч"),
    (False, "миллион", "миллиона", "миллионов"),
    (False, "миллиард", "миллиарда", "миллиардов"),
    (False, "триллион", "триллиона", "триллионов"),
)

_FRAC_UNITS: dict[int, tuple[str, str]] = {
    1: ("десятая", "десятых"),
    2: ("сотая", "сотых"),
    3: ("тысячная", "тысячных"),
}

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")

# Space-separated thousands groups in Russian notation (e.g. 100 000, 1 000 000)
_THOUSANDS_SPACE_RE = re.compile(r"(?<![\d.,])([1-9]\d{0,2}(?:[ \u00a0]\d{3})+)(?![\d])")

# Multi-dot version-like sequences (e.g. 3.14.10)
_MULTI_DOT_NUM_RE = re.compile(r"\b\d+(?:\.\d+){2,}\b")

# Signed or unsigned number pattern fragment
_NUM_CORE = (
    r"(?P<minus>(?:^|(?<=[\s(\[{\"«:;—–,]))[-−])?"
    r"(?P<int>\d+)"
    r"(?:(?P<sep>[.,])(?P<frac>\d+))?"
)

# Signed or unsigned numbers with optional decimal part and optional %
_NUMBER_RE = re.compile(_NUM_CORE + r"(?P<pct>%)?")

# Prefix currency + number (e.g. $100, -$100, €50, ₽250)
_PREFIX_CURRENCY_RE = re.compile(
    r"(?P<minus>(?:^|(?<=[\s(\[{\"«:;—–,]))[-−])?"
    r"(?P<cur>[$€₽])\s*"
    r"(?P<int>\d+)(?:(?P<sep>[.,])(?P<frac>\d+))?"
    r"(?!\d|[.,]\d)"
)

# Number + suffix currency/temperature/unit with Russian grammatical agreement
_SUFFIX_UNIT_RE = re.compile(
    _NUM_CORE
    + r"\s*(?P<unit>°[CСF]|°|₽|руб\.?|\$|€|км/ч|м/с|кг|мл|мм|см|км|кГц|кгц|Гц|гц|МБ|мб|ГБ|гб|КБ|кб|м)"
    + r"(?![А-Яа-яЁёA-Za-z])"
)

# 4-digit year with abbreviated "г." (e.g. 2026г., 2026 г.)
_YEAR_ABBREV_RE = re.compile(r"\b(?P<year>(?:1\d{3}|2\d{3}))\s*г\.(?![А-Яа-яЁё])")

# Dimensions like 100x200 or 1920×1080
_DIMENSIONS_RE = re.compile(r"(?<=\d)\s*[xх×]\s*(?=\d)", re.IGNORECASE)

# Roman numerals in Russian context (e.g. XXI век, глава IV, Пётр I)
_ROMAN_TOKEN = r"(?P<roman>M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))"
_ROMAN_AFTER_WORDS = r"(?:век\w*|столети\w*|миров\w*|квартал\w*|класс\w*|этап\w*|съезд\w*|степен\w*|категори\w*|групп\w*|поколен\w*|разряд\w*)"
_ROMAN_BEFORE_WORDS = r"(?:глав\w*|част\w*|том\w*|раздел\w*|пункт\w*|сери\w*|сезон\w*|акт\w*|П[её]тр\w*|Александр\w*|Екатерин\w*|Никола\w*|Иван\w*|Пав\w*|Карл\w*|Людовик\w*|Генрих\w*)"
_ROMAN_BEFORE_CTX_RE = re.compile(rf"\b{_ROMAN_TOKEN}(?=\s+{_ROMAN_AFTER_WORDS}\b)")
_ROMAN_AFTER_CTX_RE = re.compile(rf"(?P<prefix>\b{_ROMAN_BEFORE_WORDS}\s+){_ROMAN_TOKEN}\b")

# Common alphanumeric tech tokens expanded before digit splitting
_ALNUM_TECH_TOKENS: dict[str, str] = {
    "mp3": "эм пэ три",
    "mp4": "эм пэ четыре",
    "3d": "три дэ",
    "2d": "два дэ",
    "4k": "четыре ка",
    "8k": "восемь ка",
    "5g": "пять джи",
    "4g": "четыре джи",
    "3g": "три джи",
    "utf-8": "ю ти эф восемь",
    "utf8": "ю ти эф восемь",
    "h264": "эйч двести шестьдесят четыре",
    "x86": "икс восемьдесят шесть",
    "x64": "икс шестьдесят четыре",
}
_ALNUM_TECH_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_ALNUM_TECH_TOKENS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Common Russian abbreviations
_ABBREV_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bи\s+т\.\s*д\."), "и так далее"),
    (re.compile(r"\bи\s+т\.\s*п\."), "и тому подобное"),
    (re.compile(r"\bт\.\s*е\."), "то есть"),
    (re.compile(r"\bи\s+др\."), "и другие"),
)

# '+' after a digit (e.g. 2+а) or not marking Silero stress before a Cyrillic vowel
_PLUS_AFTER_DIGIT_RE = re.compile(r"(?<=\d)\+")
_PLUS_OP_RE = re.compile(r"\+(?![АЕЁИОУЫЭЮЯаеёиоуыэюя])")

# Keep Cyrillic, basic punctuation, spaces, and Silero '+' stress markers
_ALLOWED_CHARS_RE = re.compile(r"[^А-Яа-яЁё\s.,!?;:\-—–…+\n]")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:—–])\s+")

# Unit plural forms: (one, few, many, decimal_genitive)
_UNIT_FORMS: dict[str, tuple[str, str, str, str]] = {
    "°C": ("градус Цельсия", "градуса Цельсия", "градусов Цельсия", "градуса Цельсия"),
    "°С": ("градус Цельсия", "градуса Цельсия", "градусов Цельсия", "градуса Цельсия"),
    "°F": ("градус Фаренгейта", "градуса Фаренгейта", "градусов Фаренгейта", "градуса Фаренгейта"),
    "°": ("градус", "градуса", "градусов", "градуса"),
    "₽": ("рубль", "рубля", "рублей", "рубля"),
    "руб": ("рубль", "рубля", "рублей", "рубля"),
    "$": ("доллар", "доллара", "долларов", "доллара"),
    "€": ("евро", "евро", "евро", "евро"),
    "км/ч": ("километр в час", "километра в час", "километров в час", "километра в час"),
    "м/с": ("метр в секунду", "метра в секунду", "метров в секунду", "метра в секунду"),
    "кг": ("килограмм", "килограмма", "килограммов", "килограмма"),
    "мл": ("миллилитр", "миллилитра", "миллилитров", "миллилитра"),
    "мм": ("миллиметр", "миллиметра", "миллиметров", "миллиметра"),
    "см": ("сантиметр", "сантиметра", "сантиметров", "сантиметра"),
    "км": ("километр", "километра", "километров", "километра"),
    "м": ("метр", "метра", "метров", "метра"),
    "кГц": ("килогерц", "килогерца", "килогерц", "килогерца"),
    "Гц": ("герц", "герца", "герц", "герца"),
    "МБ": ("мегабайт", "мегабайта", "мегабайт", "мегабайта"),
    "ГБ": ("гигабайт", "гигабайта", "гигабайт", "гигабайта"),
    "КБ": ("килобайт", "килобайта", "килобайт", "килобайта"),
}


def _plural_form(n: int, one: str, few: str, many: str) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 19:
        return many
    last = n_abs % 10
    if last == 1:
        return one
    if 2 <= last <= 4:
        return few
    return many


def _adj_plural_form(n: int, singular_fem: str, plural_gen: str) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 19:
        return plural_gen
    if n_abs % 10 == 1:
        return singular_fem
    return plural_gen


def _triplet_to_words(n: int, feminine: bool = False) -> list[str]:
    words: list[str] = []
    h = n // 100
    rem = n % 100
    if h:
        words.append(_HUNDREDS[h])
    if 10 <= rem <= 19:
        words.append(_TEENS[rem - 10])
    else:
        t = rem // 10
        u = rem % 10
        if t:
            words.append(_TENS[t])
        if u:
            words.append(_UNITS_FEM[u] if feminine else _UNITS_MASC[u])
    return words


def int_to_russian(n: int, *, feminine: bool = False) -> str:
    """Convert an integer to Russian cardinal words."""
    if n < 0:
        return f"минус {int_to_russian(-n, feminine=feminine)}"
    if n == 0:
        return "ноль"
    if n >= 10**15:
        return digits_to_russian(str(n))

    parts: list[str] = []
    scale_idx = 0
    remaining = n
    while remaining > 0:
        triplet = remaining % 1000
        remaining //= 1000
        if triplet:
            scale_fem, one, few, many = _SCALES[scale_idx]
            use_fem = scale_fem if scale_idx > 0 else feminine
            chunk = _triplet_to_words(triplet, feminine=use_fem)
            if scale_idx > 0:
                chunk.append(_plural_form(triplet, one, few, many))
            parts.insert(0, " ".join(chunk))
        scale_idx += 1
    return " ".join(parts)


def digits_to_russian(digits: str) -> str:
    """Spell out a digit string one digit at a time."""
    mapping = {
        "0": "ноль",
        "1": "один",
        "2": "два",
        "3": "три",
        "4": "четыре",
        "5": "пять",
        "6": "шесть",
        "7": "семь",
        "8": "восемь",
        "9": "девять",
    }
    return " ".join(mapping[ch] for ch in digits if ch in mapping)


def _replace_multi_dot(match: re.Match[str]) -> str:
    segments = match.group(0).split(".")
    spoken = []
    for seg in segments:
        if len(seg) > 1 and seg.startswith("0"):
            spoken.append(digits_to_russian(seg))
        else:
            spoken.append(int_to_russian(int(seg)))
    return " точка ".join(spoken)


def _roman_to_int(roman: str) -> int | None:
    if not roman:
        return None
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(roman):
        val = values.get(ch)
        if val is None:
            return None
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if total > 0 else None


def _replace_roman(match: re.Match[str]) -> str:
    prefix = match.groupdict().get("prefix") or ""
    token = match.group("roman")
    val = _roman_to_int(token)
    return f"{prefix}{int_to_russian(val)}" if val is not None else match.group(0)


def _format_number_parts(
    int_str: str,
    frac_str: str | None,
    *,
    minus: str | None = None,
) -> tuple[str, int, bool]:
    """Return `(spoken_number, int_val_for_agreement, is_decimal)`."""
    prefix = "минус " if minus else ""
    if frac_str is not None:
        int_val = int(int_str)
        if len(frac_str) in _FRAC_UNITS:
            frac_val = int(frac_str)
            whole_word = int_to_russian(int_val, feminine=True)
            whole_unit = _adj_plural_form(int_val, "целая", "целых")
            frac_word = int_to_russian(frac_val, feminine=True)
            frac_one, frac_many = _FRAC_UNITS[len(frac_str)]
            frac_unit = _adj_plural_form(frac_val, frac_one, frac_many)
            return f"{prefix}{whole_word} {whole_unit} {frac_word} {frac_unit}", int_val, True
        whole_word = int_to_russian(int_val)
        frac_word = digits_to_russian(frac_str)
        return f"{prefix}{whole_word} точка {frac_word}", int_val, True

    if len(int_str) > 1 and int_str.startswith("0"):
        return f"{prefix}{digits_to_russian(int_str)}", 0, False

    int_val = int(int_str)
    return f"{prefix}{int_to_russian(int_val)}", int_val, False


def _choose_unit_form(unit_key: str, int_val: int, is_decimal: bool) -> str:
    one, few, many, dec_form = _UNIT_FORMS[unit_key]
    if is_decimal:
        return dec_form
    return _plural_form(int_val, one, few, many)


_UNIT_LOWER_ALIASES: dict[str, str] = {
    "кгц": "кГц",
    "гц": "Гц",
    "мб": "МБ",
    "гб": "ГБ",
    "кб": "КБ",
}


def _replace_prefix_currency(match: re.Match[str]) -> str:
    cur = match.group("cur")
    spoken, int_val, is_decimal = _format_number_parts(
        match.group("int"),
        match.group("frac"),
        minus=match.group("minus"),
    )
    unit_word = _choose_unit_form(cur, int_val, is_decimal)
    return f" {spoken} {unit_word} "


def _replace_suffix_unit(match: re.Match[str]) -> str:
    raw_unit = match.group("unit")
    if raw_unit.startswith("руб"):
        unit_key = "руб"
    else:
        unit_key = _UNIT_LOWER_ALIASES.get(raw_unit, raw_unit)
    spoken, int_val, is_decimal = _format_number_parts(
        match.group("int"),
        match.group("frac"),
        minus=match.group("minus"),
    )
    unit_word = _choose_unit_form(unit_key, int_val, is_decimal)
    return f"{spoken} {unit_word}"


def _replace_number(match: re.Match[str]) -> str:
    minus = match.group("minus")
    int_str = match.group("int")
    frac_str = match.group("frac")
    pct = match.group("pct")

    spoken, int_val, is_decimal = _format_number_parts(int_str, frac_str, minus=minus)
    if pct:
        if is_decimal:
            spoken += " процента"
        elif len(int_str) > 1 and int_str.startswith("0"):
            spoken += " процентов"
        else:
            spoken += " " + _plural_form(int_val, "процент", "процента", "процентов")
    return spoken


# Ordered phonetic transliteration rules for Latin fallback
_LATIN_MULTI_RULES: tuple[tuple[str, str], ...] = (
    ("shch", "щ"),
    ("tion", "шн"),
    ("sion", "жн"),
    ("tch", "ч"),
    ("sch", "ш"),
    ("igh", "ай"),
    ("ph", "ф"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
    ("th", "с"),
    ("qu", "кв"),
    ("ck", "к"),
    ("oo", "у"),
    ("ee", "и"),
    ("ea", "и"),
    ("ou", "ау"),
    ("ai", "ай"),
    ("ay", "ей"),
    ("ey", "ей"),
    ("oy", "ой"),
    ("yu", "ю"),
    ("ya", "я"),
    ("yo", "ё"),
    ("ye", "е"),
    ("ja", "я"),
    ("ju", "ю"),
    ("jo", "ё"),
)

_LATIN_SINGLE: dict[str, str] = {
    "a": "а",
    "b": "б",
    "c": "к",
    "d": "д",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "x": "кс",
    "y": "и",
    "z": "з",
}

_COMMON_TECH_WORDS: dict[str, str] = {
    "python": "пайтон",
    "linux": "линукс",
    "windows": "виндоус",
    "macos": "макос",
    "github": "гитхаб",
    "docker": "докер",
    "api": "апи",
    "cli": "си эл ай",
    "tts": "ти ти эс",
    "ai": "эй ай",
    "gpu": "джи пи ю",
    "cpu": "си пи ю",
    "wav": "вав",
    "http": "эйч ти ти пи",
    "https": "эйч ти ти пи эс",
    "url": "ю эр эл",
    "json": "джейсон",
    "sql": "эс кью эл",
    "html": "эйч ти эм эл",
    "css": "си эс эс",
    "hello": "хэллоу",
    "world": "ворлд",
}


def transliterate_latin_word(word: str) -> str:
    """Convert a Latin word to approximate Russian Cyrillic phonetics."""
    lower = word.lower()
    if lower in _COMMON_TECH_WORDS:
        return _COMMON_TECH_WORDS[lower]

    out: list[str] = []
    i = 0
    n = len(lower)
    while i < n:
        matched = False
        for src, dst in _LATIN_MULTI_RULES:
            if lower.startswith(src, i):
                out.append(dst)
                i += len(src)
                matched = True
                break
        if matched:
            continue

        ch = lower[i]
        # Soft 'c' before e/i/y
        if ch == "c" and i + 1 < n and lower[i + 1] in ("e", "i", "y"):
            out.append("с")
        # 'y' after vowel sounds like 'й'
        elif ch == "y" and i > 0 and lower[i - 1] in ("a", "e", "o", "u"):
            out.append("й")
        else:
            out.append(_LATIN_SINGLE.get(ch, ""))
        i += 1
    return "".join(out)


def has_speakable_text(text: str) -> bool:
    """Return True if `text` contains at least one Cyrillic letter Silero can pronounce."""
    return bool(_CYRILLIC_RE.search(text))


def normalize_text(text: str) -> str:
    """Normalize Russian text (numbers, units, symbols, Latin words) for Silero TTS.

    Preserves paragraph breaks and Silero's '+' stress notation before Cyrillic vowels.
    """
    if not text:
        return ""

    # Normalize line endings
    s = text.replace("\r\n", "\n").replace("\r", "\n")

    # Merge Russian space-separated thousands (e.g. 100 000 -> 100000)
    s = _THOUSANDS_SPACE_RE.sub(lambda m: re.sub(r"[ \u00a0]", "", m.group(1)), s)

    # Expand alphanumeric tech tokens (MP3, 3D, 4K, UTF-8, etc.) before number splitting
    s = _ALNUM_TECH_RE.sub(lambda m: _ALNUM_TECH_TOKENS[m.group(1).lower()], s)

    # Expand Roman numerals in Russian context (e.g. XXI век, глава IV)
    s = _ROMAN_BEFORE_CTX_RE.sub(_replace_roman, s)
    s = _ROMAN_AFTER_CTX_RE.sub(_replace_roman, s)

    # Expand common Russian abbreviations (и т.д., и т.п., т.е., и др.)
    for pattern, repl in _ABBREV_RULES:
        s = pattern.sub(repl, s)

    # Expand '+' operators (keeping Silero '+' stress marks before Cyrillic vowels)
    s = _PLUS_AFTER_DIGIT_RE.sub(" плюс ", s)
    s = _PLUS_OP_RE.sub(" плюс ", s)

    # Expand multi-dot version numbers before unit/decimal matching
    s = _MULTI_DOT_NUM_RE.sub(_replace_multi_dot, s)

    # Expand dimensions (100x200 -> 100 на 200)
    s = _DIMENSIONS_RE.sub(" на ", s)

    # Expand numbers attached to currencies, degrees, years, and common metric units
    s = _PREFIX_CURRENCY_RE.sub(_replace_prefix_currency, s)
    s = _YEAR_ABBREV_RE.sub(lambda m: f"{int_to_russian(int(m.group('year')))} год", s)
    s = _SUFFIX_UNIT_RE.sub(_replace_suffix_unit, s)

    # Expand standalone symbols not paired with a number
    s = s.replace("°C", " градусов Цельсия").replace("°С", " градусов Цельсия")
    s = s.replace("°F", " градусов Фаренгейта")
    s = s.replace("°", " градусов")
    s = s.replace("№", " номер ")
    s = s.replace("₽", " рублей")
    s = s.replace("$", " долларов ")
    s = s.replace("€", " евро ")
    s = s.replace("&", " и ")
    s = s.replace("=", " равно ")

    # Separate digits glued directly to adjacent letters (e.g. Python3, 5дней)
    s = re.sub(r"([A-Za-zА-Яа-яЁё])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([A-Za-zА-Яа-яЁё])", r"\1 \2", s)

    # Expand remaining regular/decimal/percentage numbers
    s = _NUMBER_RE.sub(_replace_number, s)
    s = s.replace("%", " процентов")

    # Phonetic Cyrillic fallback for Latin words
    s = _LATIN_WORD_RE.sub(lambda m: transliterate_latin_word(m.group(0)), s)

    # Normalize quotes/ellipses and strip characters unsupported by Silero
    s = s.replace("...", "…")
    s = _ALLOWED_CHARS_RE.sub(" ", s)
    s = re.sub(r"([,;:])(?=[А-Яа-яЁё])", r"\1 ", s)

    # Clean whitespace per paragraph while preserving paragraph boundaries (\n\n)
    paragraphs = re.split(r"\n\s*\n+", s)
    cleaned_paragraphs: list[str] = []
    for para in paragraphs:
        collapsed = re.sub(r"[ \t\n]+", " ", para).strip()
        collapsed = re.sub(r" ([.,!?;:])", r"\1", collapsed)
        if collapsed:
            cleaned_paragraphs.append(collapsed)

    return "\n\n".join(cleaned_paragraphs)


def _split_long_piece(piece: str, max_chars: int) -> list[str]:
    """Split a piece exceeding `max_chars` by clauses, then words, then hard slices."""
    piece = piece.strip()
    if len(piece) <= max_chars:
        return [piece] if piece else []

    # Try clause boundaries first
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(piece) if c.strip()]
    if len(clauses) > 1:
        merged: list[str] = []
        current = ""
        for clause in clauses:
            if len(clause) > max_chars:
                if current:
                    merged.append(current)
                    current = ""
                merged.extend(_split_by_words(clause, max_chars))
            elif not current:
                current = clause
            elif len(current) + 1 + len(clause) <= max_chars:
                current = f"{current} {clause}"
            else:
                merged.append(current)
                current = clause
        if current:
            merged.append(current)
        return merged

    return _split_by_words(piece, max_chars)


def _split_by_words(piece: str, max_chars: int) -> list[str]:
    words = piece.split()
    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            for idx in range(0, len(word), max_chars):
                chunks.append(word[idx : idx + max_chars])
        elif not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current = f"{current} {word}"
        else:
            chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def chunk_text(
    text: str,
    *,
    max_chars: int = 700,
    sentence_pause: float = 0.15,
    paragraph_pause: float = 0.35,
) -> list[tuple[str, float]]:
    """Split text into Silero-safe chunks with natural pause durations.

    Returns a list of `(chunk, pause_after_seconds)` pairs. Each chunk is guaranteed
    to be <= `max_chars` characters and contain speakable Cyrillic text.
    """
    if max_chars < 20:
        raise ValueError("max_chars must be at least 20")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    result: list[tuple[str, float]] = []

    for p_idx, para in enumerate(paragraphs):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        para_chunks: list[str] = []
        current = ""

        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    para_chunks.append(current)
                    current = ""
                para_chunks.extend(_split_long_piece(sent, max_chars))
            elif not current:
                current = sent
            elif len(current) + 1 + len(sent) <= max_chars:
                current = f"{current} {sent}"
            else:
                para_chunks.append(current)
                current = sent

        if current:
            para_chunks.append(current)

        speakable_chunks = [c for c in para_chunks if has_speakable_text(c)]
        for c_idx, chunk in enumerate(speakable_chunks):
            is_last_in_para = c_idx == len(speakable_chunks) - 1
            is_last_para = p_idx == len(paragraphs) - 1
            if is_last_in_para and is_last_para:
                pause = 0.0
            elif is_last_in_para:
                pause = paragraph_pause
            else:
                pause = sentence_pause
            result.append((chunk, pause))

    return result
