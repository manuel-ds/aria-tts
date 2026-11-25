"""The phoneme inventory: the "alphabet of sounds" the model sees.

Standard Italian has 30 phonemes: 7 vowels, 2 semivowels and 21 consonants.
On top of these come a few special symbols: the word boundary and punctuation.

Careful: "ɡ" is the IPA symbol for hard g (Unicode U+0261) and is not the ordinary
letter "g". The code always uses the IPA one.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PhonemeInfo:
    symbol: str  # the IPA symbol
    kind: str  # "vowel", "semivowel" or "consonant"
    name: str  # how we would call it in words
    example: str  # example Italian words, with the letters concerned in CAPITALS


INVENTORY: tuple[PhonemeInfo, ...] = (
    # Vowels. E and o have two timbres, but only when stressed.
    PhonemeInfo("i", "vowel", "i", "vIno"),
    PhonemeInfo("e", "vowel", "closed e", "perchÉ"),
    PhonemeInfo("ɛ", "vowel", "open e", "caffÈ"),
    PhonemeInfo("a", "vowel", "a", "cAsa"),
    PhonemeInfo("ɔ", "vowel", "open o", "perÒ"),
    PhonemeInfo("o", "vowel", "closed o", "sOle"),
    PhonemeInfo("u", "vowel", "u", "lUna"),
    # Semivowels: a "weak" i or u leaning on another vowel.
    PhonemeInfo("j", "semivowel", "semivowel i", "pIano"),
    PhonemeInfo("w", "semivowel", "semivowel u", "qUando"),
    # Consonants.
    PhonemeInfo("p", "consonant", "p", "Pane"),
    PhonemeInfo("b", "consonant", "b", "Bene"),
    PhonemeInfo("t", "consonant", "t", "Tela"),
    PhonemeInfo("d", "consonant", "d", "Dado"),
    PhonemeInfo("k", "consonant", "hard c", "Casa, CHiave"),
    PhonemeInfo("ɡ", "consonant", "hard g", "Gatto, GHiro"),
    PhonemeInfo("ts", "consonant", "voiceless z", "Zio, piZZa"),
    PhonemeInfo("dz", "consonant", "voiced z", "Zero, meZZo"),
    PhonemeInfo("tʃ", "consonant", "soft c", "Cena, Ciao"),
    PhonemeInfo("dʒ", "consonant", "soft g", "Gelo, Giallo"),
    PhonemeInfo("f", "consonant", "f", "Fame"),
    PhonemeInfo("v", "consonant", "v", "Vino"),
    PhonemeInfo("s", "consonant", "voiceless s", "Sole, roSSo"),
    PhonemeInfo("z", "consonant", "voiced s", "Sbaglio, Smettere"),
    PhonemeInfo("ʃ", "consonant", "soft sc", "SCena, peSCe"),
    PhonemeInfo("m", "consonant", "m", "Mare"),
    PhonemeInfo("n", "consonant", "n", "Naso"),
    PhonemeInfo("ɲ", "consonant", "gn", "baGNo"),
    PhonemeInfo("l", "consonant", "l", "Luna"),
    PhonemeInfo("ʎ", "consonant", "gli", "fiGLIo"),
    PhonemeInfo("r", "consonant", "r", "Rana"),
)

SYMBOLS = frozenset(f.symbol for f in INVENTORY)

# Symbols that are not sounds, but tell the model useful things about rhythm and melody.
SPECIAL = {
    "|": "boundary between two words",
    ",": "comma: short pause",
    ";": "semicolon: medium pause",
    ":": "colon: medium pause",
    ".": "full stop: end of the sentence, the voice falls",
    "!": "exclamation",
    "?": "question: the voice often rises",
    "…": "trailing off",
}
