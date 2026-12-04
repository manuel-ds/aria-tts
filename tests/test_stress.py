import pytest

from aria.stress import _read_list, place_stress, dictionary, nuclei, verify
from aria.phonemes import format_phonemes, transcribe_sentence
from aria.letters import ACCENTED

# (written word, expected stressed word). Stressed e/o here are the closed ones unless a rule says otherwise.
CASES = [
    ("casa", "càsa"),  # penultimate
    ("città", "città"),  # accent already written
    ("farmacia", "farmacìa"),  # dictionary
    ("mio", "mìo"),  # hiatus
    ("due", "dùe"),
    ("lui", "lùi"),
    ("qui", "quì"),  # the u of "qu" is not a syllable
    ("il", "il"),  # unstressed monosyllable
    ("mai", "mài"),  # diphthong: a single syllable
    ("ciao", "ciào"),
    ("aiuto", "aiùto"),
    ("aiuola", "aiuòla"),  # uo: open o
    ("italia", "itàlia"),
    ("acqua", "àcqua"),
    ("bellissimo", "bellìssimo"),  # antepenult endings
    ("possibile", "possìbile"),
    ("musica", "mùsica"),
    ("avevano", "avévano"),
    ("psicologia", "psicologìa"),  # ending -ìa
    ("Napoli", "nàpoli"),  # capitals
]


@pytest.mark.parametrize("word, expected", CASES)
def test_place_stress(word, expected):
    assert place_stress(word).word == expected


@pytest.mark.parametrize(
    "word, syllables", [("casa", 2), ("piano", 2), ("mai", 1), ("aiuola", 3), ("febbraio", 3)]
)
def test_count_syllables(word, syllables):
    assert len(nuclei(word)) == syllables


def test_sentence_with_automatic_stress():
    assert (
        format_phonemes(transcribe_sentence("Ci vediamo alle tre in farmacia?"))
        == "tʃ i | v e d j ˈa m o | ˈa lː e | t r ˈe | i n | f a r m a tʃ ˈi a ?"
    )


def test_apostrophe_only_the_last_part_is_stressed():
    # "dell'anno": "dell" leans on "anno", stressed on the penultimate
    assert format_phonemes(transcribe_sentence("dell'anno")) == "d e lː ˈa nː o"
    # "anch'io": a single stress, on the i of "io"
    assert format_phonemes(transcribe_sentence("anch'io")) == "a n k ˈi o"


def _stresses(word: str) -> int:
    return sum(ch in ACCENTED for ch in word)


def test_dictionary_well_written():
    for word in dictionary().values():
        assert _stresses(word) == 1, f"'{word}' must have exactly one accent"


def test_exam_list_well_written():
    for word in _read_list("stress_check.txt").values():
        assert _stresses(word) <= 1, f"'{word}' has more than one accent"


def test_no_exam_word_in_the_dictionary():
    """If an exam word is in the dictionary, the check no longer measures anything."""
    copied = set(_read_list("stress_check.txt")) & set(dictionary())
    assert not copied, f"exam words copied into the dictionary: {sorted(copied)}"


def test_the_rules_do_not_get_worse():
    """A new rule must not bring the score below the current level."""
    r = verify()
    errors = list(r["levels"].values())[-1]
    assert (r["total"] - len(errors)) / r["total"] >= 0.77
    tried = r["tried_timbres"]
    assert (tried - len(r["timbre_errors"])) / tried >= 0.9


# (word, expected stressed word): the timbre of e/o
TIMBRES = [
    ("piede", "piède"),  # ie: open
    ("buono", "buòno"),  # uo: open
    ("questo", "quésto"),  # qu is not a uo/ie diphthong: stays closed
    ("amore", "amóre"),  # -ore
    ("dente", "dènte"),  # -ente
    ("lentamente", "lentaménte"),  # -mente wins over -ente
    ("paese", "paése"),  # -ese wins over the hiatus
    ("idea", "idèa"),  # hiatus
    ("ho", "hò"),  # monosyllable in -o
    ("bene", "bène"),  # dictionary
]


@pytest.mark.parametrize("word, expected", TIMBRES)
def test_timbre(word, expected):
    assert place_stress(word).word == expected


def test_wrongly_written_accent_is_fixed():
    assert place_stress("perchè").word == "perché"
    assert place_stress("ventitrè").word == "ventitré"


# --- pronouns attached to the end of the verb -------------------------------------------


@pytest.mark.parametrize(
    "word, correct",
    [
        ("telefonami", "telèfonami"), ("chiamami", "chiàmami"), ("scusami", "scùsami"),
        ("portamelo", "pòrtamelo"),  # imperatives from the list
        ("dimmelo", "dìmmelo"), ("dammi", "dàmmi"), ("vattene", "vàttene"),  # one syllable, doubled consonant
        ("guardandolo", "guardàndolo"), ("dicendogli", "dicèndogli"), ("parlandone", "parlàndone"),  # gerunds
        ("guardatelo", "guardàtelo"), ("fatelo", "fàtelo"),  # plural imperatives
        ("conoscerti", "conóscerti"), ("esserci", "èsserci"), ("prenderlo", "prènderlo"),
        ("mangiarselo", "mangiàrselo"), ("farmelo", "fàrmelo"), ("spegnerlo", "spègnerlo"),  # infinitives + clitics
    ],
)  # fmt: skip
def test_the_verb_keeps_its_stress(word, correct):
    assert place_stress(word).word == correct


@pytest.mark.parametrize(
    "word, correct",
    [
        ("amici", "amìci"), ("fermati", "fermàti"), ("chiamavi", "chiamàvi"), ("vestiti", "vestìti"),
        ("tendone", "tendóne"), ("catene", "caténe"), ("aprile", "aprìle"), ("portale", "portàle"),
        ("mangiarlo", "mangiàrlo"),
    ],
)  # fmt: skip
def test_words_that_look_like_verbs_with_pronouns_stay_right(word, correct):
    assert place_stress(word).word == correct


@pytest.mark.parametrize(
    "word, correct",
    [("ventisei", "ventisèi"), ("duemilaventisei", "duemilaventisèi"), ("trentatre", "trentatré"),
     ("sei", "sèi"), ("trentasette", "trentasètte"), ("seicento", "seicènto"), ("ventuno", "ventùno"),
     ("centottanta", "centottànta"), ("diciassette", "diciassètte"), ("un", "un"), ("uno", "ùno")],
)  # fmt: skip
def test_numbers_take_the_stress_of_their_last_piece(word, correct):
    assert place_stress(word).word == correct



def test_present_plural_verbs_keep_the_stress_of_the_singular():
    from aria.stress import place_stress

    for word, right in [("rilassano", "rilàssano"), ("usano", "ùsano"), ("scrivono", "scrìvono"),
                        ("capiscono", "capìscono"), ("verificano", "verìficano"), ("mettono", "méttono")]:  # fmt: skip
        assert place_stress(word).word == right, word
    # words that are not verbs, or more often something else, stay as they were
    for word, right in [("capitano", "capitàno"), ("milano", "milàno"), ("italiano", "italiàno"),
                        ("lontano", "lontàno"), ("perdono", "perdóno")]:  # fmt: skip
        assert place_stress(word).word == right, word
