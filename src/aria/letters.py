"""The letters of written Italian: vowels and accented letters.

A separate module because both reading (phonemes.py) and stress (stress.py) need it.
"""

import unicodedata

VOWELS = frozenset("aeiou")

# Accented letter → (base letter, phoneme).
# The grave accent (è, ò) marks an open vowel, the acute accent (é, ó) a closed one.
# For a, i and u the kind of accent does not change the sound.
ACCENTED = {
    "à": ("a", "a"), "á": ("a", "a"),
    "è": ("e", "ɛ"), "é": ("e", "e"),
    "ì": ("i", "i"), "í": ("i", "i"),
    "ò": ("o", "ɔ"), "ó": ("o", "o"),
    "ù": ("u", "u"), "ú": ("u", "u"),
}  # fmt: skip

# Vowel → the same vowel with an accent. For e/o this is the closed one (é, ó); stress.py
# decides the real timbre where it can.
WITH_ACCENT = {"a": "à", "e": "é", "i": "ì", "o": "ó", "u": "ù"}


def normalize(text: str) -> str:
    """Lowercase, with every accented letter as a single character (Unicode NFC form)."""
    return unicodedata.normalize("NFC", text.lower())


def strip_accents(text: str) -> str:
    """ "città" → "citta"."""
    return "".join(ACCENTED[ch][0] if ch in ACCENTED else ch for ch in text)


def has_accent(text: str) -> bool:
    return any(ch in ACCENTED for ch in text)


# The pieces Italian numbers are written with: "duemilaventisei" = due + mila + venti + sei.
# Includes the shortened forms before a vowel ("vent" + "uno", "cent" + "ottanta").
NUMBER_PIECES = (
    "uno", "un", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove",
    "dieci", "undici", "dodici", "tredici", "quattordici", "quindici", "sedici",
    "diciassette", "diciotto", "diciannove",
    "venti", "vent", "trenta", "trent", "quaranta", "quarant", "cinquanta", "cinquant",
    "sessanta", "sessant", "settanta", "settant", "ottanta", "ottant", "novanta", "novant",
    "cento", "cent", "mille", "mila", "milione", "milioni", "miliardo", "miliardi",
)  # fmt: skip


def number_pieces(word: str) -> list[str] | None:
    """A number written in words, split into its pieces ("ventisèi" → ["venti", "sei"]).
    None if the word is not made only of number pieces."""
    word = strip_accents(normalize(word))
    from_here = {len(word): []}  # from_here[i]: the pieces that read the word from letter i to the end
    for i in range(len(word) - 1, -1, -1):
        for piece in NUMBER_PIECES:
            if word.startswith(piece, i) and i + len(piece) in from_here:
                from_here[i] = [piece, *from_here[i + len(piece)]]
                break
    return from_here.get(0)
