import pytest

from aria import phonemes
from aria.phonemes import format_phonemes, transcribe_sentence, transcribe_word
from aria.inventory import INVENTORY, SYMBOLS, SPECIAL

# (word with the accent written, expected transcription)
CASES = [
    # vowels, stress, doubles
    ("gàtto", "ɡ ˈa tː o"),
    ("dòrme", "d ˈɔ r m e"),
    ("divàno", "d i v ˈa n o"),
    ("bene", "b e n e"),  # no written accent: no stress, closed e/o
    ("Città", "tʃ i tː ˈa"),  # capitals and a final accent already written
    ("perché", "p e r k ˈe"),
    ("però", "p e r ˈɔ"),
    ("hànno", "ˈa nː o"),  # silent h
    # c and g, hard and soft
    ("ciào", "tʃ ˈa o"),  # silent i
    ("cièlo", "tʃ ˈɛ l o"),
    ("camìcie", "k a m ˈi tʃ e"),
    ("chiàve", "k j ˈa v e"),
    ("ghiàccio", "ɡ j ˈa tʃː o"),
    ("gèlo", "dʒ ˈɛ l o"),
    ("giàllo", "dʒ ˈa lː o"),
    ("òggi", "ˈɔ dʒː i"),
    ("màggio", "m ˈa dʒː o"),
    # gli, gn, sc
    ("fìglio", "f ˈi ʎː o"),
    ("gli", "ʎ i"),
    ("glìcine", "ɡ l ˈi tʃ i n e"),  # exception: hard gl
    ("bàgno", "b ˈa ɲː o"),
    ("gnòcchi", "ɲ ˈɔ kː i"),  # not long at the start of a word
    ("sogniàmo", "s o ɲː ˈa m o"),
    ("compagnìa", "k o m p a ɲː ˈi a"),
    ("scèna", "ʃ ˈɛ n a"),
    ("pésce", "p ˈe ʃː e"),
    ("sciènza", "ʃ ˈɛ n ts a"),
    ("lasciàre", "l a ʃː ˈa r e"),
    ("schérzo", "s k ˈe r ts o"),
    # voiced s before a voiced consonant
    ("sbàglio", "z b ˈa ʎː o"),
    ("sméttere", "z m ˈe tː e r e"),
    # q, and u and i as semivowels
    ("àcqua", "ˈa kː w a"),
    ("quàndo", "k w ˈa n d o"),
    ("uòmo", "w ˈɔ m o"),
    ("guèrra", "ɡ w ˈɛ rː a"),
    ("aiùto", "a j ˈu t o"),
    ("farmacìa", "f a r m a tʃ ˈi a"),  # stressed i: pronounced
    # z
    ("azióne", "a tsː j ˈo n e"),
    ("pìzza", "p ˈi tsː a"),
    ("zèro", "dz ˈɛ r o"),
    # foreign letters
    ("taxi", "t a k s i"),
]


@pytest.mark.parametrize("word, expected", CASES)
def test_words(word, expected):
    assert format_phonemes(transcribe_word(word)) == expected


@pytest.mark.parametrize(
    "word, expected",
    [
        ("staséra", "s t a s ˈe r a"),  # sta + sera
        ("girasóle", "dʒ i r a s ˈo l e"),
        ("ventisèi", "v e n t i s ˈɛ i"),  # compound numbers: venti + sei
        ("trentasètte", "t r e n t a s ˈɛ tː e"),
        ("centosessànta", "tʃ e n t o s e sː ˈa n t a"),
        ("milleseicènto", "m i lː e s e i tʃ ˈɛ n t o"),
        ("ròsa", "r ˈɔ z a"),  # the others stay as INTERVOCALIC_S says
        ("rosètte", "r o z ˈɛ tː e"),  # "sette" is not a number piece here
    ],
)  # fmt: skip
def test_in_compounds_the_s_of_the_second_piece_stays_voiceless(word, expected):
    assert format_phonemes(transcribe_word(word)) == expected


@pytest.mark.parametrize("pronunciation", ["s", "z"])
def test_intervocalic_s_is_configurable(monkeypatch, pronunciation):
    monkeypatch.setattr(phonemes, "INTERVOCALIC_S", pronunciation)
    assert format_phonemes(transcribe_word("càsa")) == f"k ˈa {pronunciation} a"


def test_sentence():
    assert (
        format_phonemes(transcribe_sentence("Ci vediàmo àlle òtto?"))
        == "tʃ i | v e d j ˈa m o | ˈa lː e | ˈɔ tː o ?"
    )


def test_apostrophe_and_punctuation():
    assert format_phonemes(transcribe_sentence("C'è l'àcqua, però!")) == "tʃ ˈɛ | l ˈa kː w a , p e r ˈɔ !"


def test_complete_inventory():
    assert len(INVENTORY) == 30


def test_only_inventory_symbols():
    for word, _ in CASES:
        for f in transcribe_word(word):
            assert f.symbol in SYMBOLS, (word, f.symbol)
    for f in transcribe_sentence("Ci vediàmo àlle òtto? Sì, a dòpo!"):
        assert f.symbol in SYMBOLS or f.symbol in SPECIAL
