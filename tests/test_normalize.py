import pytest

from aria.phonemes import format_phonemes, transcribe_sentence
from aria.normalize import normalize_text, number, ordinal

NUMBERS = [
    (0, "zèro"),
    (8, "òtto"),
    (15, "quìndici"),
    (21, "ventùno"),  # venti + uno drops the i
    (23, "ventitré"),
    (28, "ventòtto"),
    (101, "centoùno"),
    (180, "centottànta"),
    (200, "duecènto"),
    (1001, "milleùno"),
    (2026, "duemilaventisèi"),  # the stress falls on the last piece
    (21000, "ventunomìla"),
    (1_000_000, "un milióne"),
    (2_500_000, "dùe milióni cinquecentomìla"),
]


@pytest.mark.parametrize("n, expected", NUMBERS)
def test_number(n, expected):
    assert number(n) == expected


def test_ordinal():
    assert ordinal(3) == "tèrzo"
    assert ordinal(1, female=True) == "prìma"
    assert ordinal(21) == "ventunèsimo"
    assert ordinal(23) == "ventitreèsimo"


SENTENCES = [
    ("Ci vediamo alle 8?", "Ci vediamo alle òtto?"),
    (
        "Il 15/3/2026 alle 15:30 ho speso 34,50 €.",
        "Il quìndici màrzo duemilaventisèi alle quìndici e trénta ho speso trentaquàttro èuro e cinquànta.",
    ),
    ("al 3° piano", "al tèrzo piano"),
    ("il 20% degli italiani", "il vénti per cènto degli italiani"),
    ("costa 1 euro", "costa un èuro"),
    ("0,50€", "cinquànta centèsimi"),
    ("1.000 persone", "mìlle persone"),
    ("3,14", "tré vìrgola quattórdici"),
    ("il 1 maggio", "il prìmo maggio"),
    ("Luigi XIV", "Luigi quattordicèsimo"),
    ("la RAI e l'ONU", "la rai e l'onu"),  # acronyms read as words
    ("il PD e la BMW", "il pì dì e la bì èmme dóppia vù"),  # acronyms letter by letter
    ("la TV", "la tivù"),
    ("dott. Rossi", "dottór Rossi"),
    ("chiama il 3331234567", "chiama il tré tré tré ùno dùe tré quàttro cìnque sèi sètte"),
]


@pytest.mark.parametrize("text, expected", SENTENCES)
def test_normalize(text, expected):
    assert normalize_text(text) == expected


def test_text_without_numbers_does_not_change():
    sentence = "C'è l'àcqua, però!"
    assert normalize_text(sentence) == sentence


def test_numbers_in_a_sentence():
    assert format_phonemes(transcribe_sentence("alle 8")) == "ˈa lː e | ˈɔ tː o"


# --- foreign words -----------------------------------------------------------------------


def test_foreign_words_are_read_the_italian_way():
    from aria.normalize import normalize_text

    assert normalize_text("Nel weekend ho aggiornato il computer e il mouse.") == \
        "Nel uikènd ho aggiornato il compiùter e il màus."  # fmt: skip
    assert normalize_text("Mandami una e-mail con il link del meeting.") == "Mandami una imèil con il lìnk del mìting."
    assert normalize_text("Il Wi-Fi non va, OK?") == "Il uaifài non va, okèi?"  # not "o cappa": it is not an acronym
    assert normalize_text("Ti mando l'e-mail.") == "Ti mando l'imèil."


def test_italian_words_are_left_alone():
    from aria.normalize import normalize_text

    sentence = "Le file di sedie, lo star bene e il remail restano come sono."
    assert normalize_text(sentence) == sentence


def test_each_foreign_word_is_written_with_a_single_accent():
    from aria.phonemes import transcribe_sentence
    from aria.letters import has_accent
    from aria.model import encode
    from aria.normalize import FOREIGN_WORDS

    assert len(FOREIGN_WORDS) > 80
    for foreign, italian in FOREIGN_WORDS.items():
        for part in italian.replace("-", " ").split():
            assert sum(has_accent(c) for c in part) == 1, f"{foreign} → {italian}: one accent per word"
        encode([str(f) for f in transcribe_sentence(italian)])  # only sounds from our inventory
