"""Text normalization: numbers, dates, times, prices, acronyms and abbreviations become words.

    "Il 15/3 alle 15:30 ho speso 34,50 €"
  → "Il quìndici màrzo alle quìndici e trénta ho speso trentaquàttro èuro e cinquànta"

The words come out with the accent already written ("ventisèi"), so the phonemizer does not
have to guess it. The least exciting part, but indispensable: a TTS that reads "15" as
"one five" is no use to anyone.

Try:  uv run python -m aria.normalize "Il 15/3/2026 alle 15:30 ho speso 34,50 €"
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from aria.letters import strip_accents

# ---------------------------------------------------------------------------------------
# Numbers in words
# ---------------------------------------------------------------------------------------

UNITS = (
    "zèro", "ùno", "dùe", "tré", "quàttro", "cìnque", "sèi", "sètte", "òtto", "nòve",
    "dièci", "ùndici", "dódici", "trédici", "quattórdici", "quìndici", "sédici",
    "diciassètte", "diciòtto", "diciannòve",
)  # fmt: skip
TENS = {
    2: "vénti", 3: "trénta", 4: "quarànta", 5: "cinquànta",
    6: "sessànta", 7: "settànta", 8: "ottànta", 9: "novànta",
}  # fmt: skip
ORDINALS = (
    "", "prìmo", "secóndo", "tèrzo", "quàrto", "quìnto",
    "sèsto", "sèttimo", "ottàvo", "nòno", "dècimo",
)  # fmt: skip
MONTHS = (
    "gennàio", "febbràio", "màrzo", "aprìle", "màggio", "giùgno",
    "lùglio", "agósto", "settèmbre", "ottóbre", "novèmbre", "dicèmbre",
)  # fmt: skip

# Tens drop their final vowel before "uno" and "otto": ventuno, trentotto.
ELIDING = frozenset(TENS.values()) | {"cènto"}


def _join(components: list[str]) -> str:
    """Joins the pieces of a number into one word: ["dùe", "mìla", "vénti", "sèi"].

    In compound numbers the main stress falls on the last piece, so the accent is removed
    from all the others: "duemilaventisèi".
    """
    pieces = []
    for k, piece in enumerate(components):
        last = k == len(components) - 1
        following = "" if last else strip_accents(components[k + 1])
        if piece in ELIDING and following[:1] in ("u", "o"):
            if piece != "cènto" or following.startswith("ottant"):  # centottanta, but centouno
                piece = piece[:-1]
        pieces.append(piece if last else strip_accents(piece))
    return "".join(pieces)


def _below_hundred(n: int) -> list[str]:
    if n < 20:
        return [UNITS[n]]
    tens, units = divmod(n, 10)
    return [TENS[tens]] + ([UNITS[units]] if units else [])


def _below_thousand(n: int) -> list[str]:
    hundreds, rest = divmod(n, 100)
    pieces = []
    if hundreds:
        pieces += ["cènto"] if hundreds == 1 else [UNITS[hundreds], "cènto"]
    if rest:
        pieces += _below_hundred(rest)
    return pieces


def number(n: int) -> str:
    """2026 → "duemilaventisèi"."""
    if n == 0:
        return UNITS[0]
    if n < 0:
        return "méno " + number(-n)
    words = []
    for value, one, many in ((10**9, "un miliàrdo", "miliàrdi"), (10**6, "un milióne", "milióni")):
        n_items, n = divmod(n, value)
        if n_items:
            words.append(one if n_items == 1 else f"{number(n_items)} {many}")
    thousands, rest = divmod(n, 1000)
    pieces = []
    if thousands == 1:
        pieces.append("mìlle")
    elif thousands:
        pieces += _below_thousand(thousands) + ["mìla"]
    if rest:
        pieces += _below_thousand(rest)
    if pieces:
        words.append(_join(pieces))
    return " ".join(words)


def ordinal(n: int, female: bool = False) -> str:
    """3 → "tèrzo", 21 → "ventunèsimo"."""
    if n <= 10:
        word = ORDINALS[n]
    else:
        base = strip_accents(number(n))
        # "ventitre" and "ventisei" keep their final vowel: ventitreesimo, ventiseiesimo
        word = (base if base.endswith(("tre", "sei")) else base[:-1]) + "èsimo"
    return word[:-1] + "a" if female else word


# ---------------------------------------------------------------------------------------
# Pieces of text that contain numbers
# ---------------------------------------------------------------------------------------

NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?"  # 1.234,56 or 1234,56


def _integer(text: str) -> int:
    return int(text.replace(".", "")) if text else 0


def _number_in_words(text: str) -> str:
    """ "1.234,5" → "milleduecentotrentaquàttro vìrgola cìnque"."""
    whole, _, decimals = text.partition(",")
    if len(whole) >= 10 and "." not in whole:  # phone numbers: digit by digit
        return " ".join(UNITS[int(c)] for c in whole)
    words = number(_integer(whole))
    if decimals:
        if decimals.startswith("0"):
            words += " vìrgola " + " ".join(UNITS[int(c)] for c in decimals)
        else:
            words += " vìrgola " + number(int(decimals))
    return words


def _money(text: str, one: str, many: str) -> str:
    """ "34,50" in euro → "trentaquàttro èuro e cinquànta"."""
    whole, _, cent = text.partition(",")
    units = _integer(whole)
    cents_part = int((cent + "0")[:2]) if cent else 0
    parts = []
    if units:
        parts.append(f"un {one}" if units == 1 else f"{number(units)} {many}")
    if cents_part:
        if units:
            parts.append(f"e {number(cents_part)}")
        else:
            parts.append("un centèsimo" if cents_part == 1 else f"{number(cents_part)} centèsimi")
    return " ".join(parts) or f"zèro {many}"


def _date(m: re.Match) -> str:
    day, month, year = int(m[1]), int(m[2]), m[3]
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m[0]
    words = ["prìmo" if day == 1 else number(day), MONTHS[month - 1]]
    if year:
        words.append(number(int(year)))
    return " ".join(words)


def _time(m: re.Match) -> str:
    hours, minutes = int(m[1]), int(m[2])
    hours_word = "ùna" if hours == 1 else number(hours)
    return hours_word if minutes == 0 else f"{hours_word} e {number(minutes)}"


# ---------------------------------------------------------------------------------------
# Acronyms, Roman numerals, abbreviations, symbols
# ---------------------------------------------------------------------------------------

LETTER_NAMES = {
    "A": "à", "B": "bì", "C": "cì", "D": "dì", "E": "é", "F": "èffe", "G": "gì",
    "H": "àcca", "I": "ì", "J": "ì lùnga", "K": "càppa", "L": "èlle", "M": "èmme",
    "N": "ènne", "O": "ò", "P": "pì", "Q": "cù", "R": "èrre", "S": "èsse", "T": "tì",
    "U": "ù", "V": "vù", "W": "dóppia vù", "X": "ìcs", "Y": "ìpsilon", "Z": "zèta",
}  # fmt: skip
SPECIAL_ACRONYMS = {"OK": "okèi", "TV": "tivù"}

# Two-consonant clusters an Italian word can start with.
ONSETS = frozenset(
    "pr tr br dr cr gr fr pl bl cl gl fl sp st sc sm sn sl sv sb sd sg".split()
)


def _reads_as_word(acronym: str) -> bool:
    """ "RAI", "NATO", "FIAT" are read as words; "PD", "BMW", "CGIL" letter by letter."""
    s = acronym.lower()
    if len(s) < 3 or not any(c in "aeiou" for c in s):
        return False
    groups = re.findall(r"[^aeiou]+", s)
    if any(len(g) >= 3 for g in groups):
        return False
    if s[0] not in "aeiou" and s[1] not in "aeiou" and s[:2] not in ONSETS:
        return False
    return not (s[-1] not in "aeiou" and len(groups[-1]) >= 2)  # no "ASL" read as a word


def _acronym(m: re.Match) -> str:
    acronym = m[0]
    if acronym in SPECIAL_ACRONYMS:
        return SPECIAL_ACRONYMS[acronym]
    if _reads_as_word(acronym):
        return acronym.lower()
    return " ".join(LETTER_NAMES[c] for c in acronym)


def _roman(m: re.Match) -> str:
    """ "XXI" → "ventunèsimo" (21st century, Louis XIV). Only I, V and X, up to 39."""
    values = {"I": 1, "V": 5, "X": 10}
    total, maximum = 0, 0
    for c in reversed(m[0]):
        v = values[c]
        total += -v if v < maximum else v
        maximum = max(maximum, v)
    tens, units = divmod(total, 10)
    right = "X" * tens + ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")[units]
    return ordinal(total) if right == m[0] else m[0]


ABBREVIATIONS = {
    "dott.ssa": "dottoréssa", "prof.ssa": "professoréssa", "sig.ra": "signóra",
    "dott.": "dottór", "prof.": "professór", "sigg.": "signóri", "sig.": "signór",
    "avv.": "avvocàto", "ing.": "ingegnère", "ecc.": "eccètera", "es.": "esèmpio",
    "pag.": "pàgina", "tel.": "telèfono", "n.": "nùmero",
    "km/h": "chilòmetri all'óra", "km": "chilòmetri", "kg": "chìli",
    "cm": "centìmetri", "mm": "millìmetri",
}  # fmt: skip
_ABBREVIATIONS = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(a) for a in ABBREVIATIONS) + r")(?!\w)", re.IGNORECASE
)

SYMBOLS = {"&": " e ", "@": " chiocciola ", "+": " più ", "=": " uguale "}

# ---------------------------------------------------------------------------------------
# The whole normalization
# ---------------------------------------------------------------------------------------

_WRITTEN_MONTHS = "gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre"

# The substitutions, in the order they are applied. Order matters: prices ("34,50 €") must
# be recognized before plain numbers, otherwise "34,50" would become
# "trentaquattro virgola cinquanta" and the € symbol would be left alone.
SUBSTITUTIONS = [
    (rf"€\s?({NUM})|({NUM})\s?(?:€|\beuro\b)", lambda m: _money(m[1] or m[2], "èuro", "èuro")),
    (rf"\$\s?({NUM})|({NUM})\s?\$", lambda m: _money(m[1] or m[2], "dòllaro", "dòllari")),
    (rf"({NUM})\s?%", lambda m: _number_in_words(m[1]) + " per cènto"),
    (rf"({NUM})\s?°\s?C\b", lambda m: _number_in_words(m[1]) + " gràdi"),
    (r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b", _date),
    (r"\b([01]?\d|2[0-4])[:.]([0-5]\d)\b", _time),
    (r"\b(\d+)\s?([°ºª])", lambda m: ordinal(int(m[1]), female=m[2] == "ª")),
    (rf"\b1(?=\s+(?:{_WRITTEN_MONTHS})\b)", lambda m: "prìmo"),
    (r"(^|\s)-(?=\d)", lambda m: m[1] + "méno "),
    (rf"\b({NUM})\b", lambda m: _number_in_words(m[1])),
    (r"\b[IVX]{2,}\b", _roman),
    (r"\b[A-Z]{2,6}\b", _acronym),
]
# These two ignore case ("Euro", "Marzo"); acronyms don't.
_NO_CAPITALS = {SUBSTITUTIONS[0][0], SUBSTITUTIONS[7][0]}


def _read_foreign() -> dict[str, str]:
    """resources/foreign_words.txt: "foreign word = how an Italian pronounces it"."""
    words = {}
    for row in (Path(__file__).parent / "resources" / "foreign_words.txt").read_text(encoding="utf-8").splitlines():
        row = row.split("#")[0].strip()
        if "=" in row:
            foreign, italian = (part.strip() for part in row.split("=", 1))
            words[foreign.lower()] = italian
    return words


FOREIGN_WORDS = _read_foreign()
# Longest first ("smart working" before "smart"); whole words only, hyphens included.
_FOREIGN = re.compile(
    r"(?<![\w-])(" + "|".join(re.escape(p) for p in sorted(FOREIGN_WORDS, key=len, reverse=True)) + r")(?![\w-])",
    re.IGNORECASE,
)


def foreign_words(text: str) -> str:
    """Rewrites foreign words the way an Italian pronounces them: "il weekend" → "il uìkend"."""
    return _FOREIGN.sub(lambda m: FOREIGN_WORDS[m[1].lower()], text)


def normalize_text(text: str) -> str:
    """Rewrites in words everything that can't be read as it is."""
    text = foreign_words(text)  # first: "OK" is not an acronym, "e-mail" must not be split
    for schema, substitute in SUBSTITUTIONS:
        flags = re.IGNORECASE if schema in _NO_CAPITALS else 0
        text = re.sub(schema, substitute, text, flags=flags)
    text = _ABBREVIATIONS.sub(lambda m: ABBREVIATIONS[m[1].lower()], text)
    for symbol, word in SYMBOLS.items():
        text = text.replace(symbol, word)
    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    for row in sys.argv[1:] or sys.stdin:
        print(normalize_text(row))
