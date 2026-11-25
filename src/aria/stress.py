"""Italian stress: where the stress falls, and whether a stressed e/o is open or closed.

Takes a word and decides which vowel carries the stress, returning the word with the accent
written: "divano" → "divàno". The result then goes to the reader in aria.phonemes, which
already knows how to turn it into phonemes.

POSITION. Decisions are taken in order, from the safest to the least safe:
  1. the accent is already written ("città")          → keep it
  2. the word is in the dictionary ("farmacia")       → use the dictionary
  3. special rules: hiatus, monosyllables, endings    → e.g. "-issimo" is stressed on the antepenult
  4. otherwise                                        → penultimate syllable (the most common case)

TIMBRE. If the stress falls on an e or an o, decide whether it is open (è, ò) or closed (é, ó):
  1. diphthongs: "ie" has an open e (piède), "uo" an open o (buòno)
  2. typical endings: "-ore" has a closed o (amóre), "-ente" an open e (dènte)…
  3. otherwise the closed one

Try:  uv run python -m aria.stress divano farmacia musica amore piede
      uv run python -m aria.stress --verify
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from aria.letters import ACCENTED, WITH_ACCENT, VOWELS, has_accent, normalize, number_pieces, strip_accents

DATA = Path(__file__).parent / "resources"

STRONG_VOWELS = frozenset("aeo")  # "strong" vowels: always form a syllable
WEAK_VOWELS = frozenset("iu")  # "weak" vowels: next to another vowel they often don't

# Monosyllables with no stress of their own: in the sentence they lean on the next word.
UNSTRESSED_WORDS = frozenset({
    # articles
    "il", "lo", "la", "i", "gli", "le", "un",
    # prepositions, also combined with articles
    "di", "a", "da", "in", "con", "su", "per", "tra", "fra",
    "del", "dal", "nel", "col", "sul", "al", "dei", "dai", "nei", "coi", "sui", "ai",
    "dell", "dall", "nell", "sull", "all",
    # conjunctions
    "e", "ed", "o", "od", "ma", "se", "che", "non",
    # pronouns that lean on the verb
    "mi", "ti", "si", "ci", "vi", "ne",
})  # fmt: skip

# Endings that put the stress on the antepenultimate syllable ("sdrucciole" words).
ANTEPENULT_ENDINGS = (
    "issimo", "issima", "issimi", "issime",  # bellìssimo
    "abile", "abili", "ibile", "ibili",  # possìbile
    "evole", "evoli",  # piacévole
    "ologo", "ologa", "ologi", "ologhe",  # psicòlogo
    "esimo", "esima", "esimi", "esime",  # ventèsimo
    "agine", "agini", "aggine", "aggini", "igine", "igini",  # immàgine, orìgine
    "ico", "ica", "iche",  # mùsica, pùbblico (exceptions like "amico" are in the dictionary)
    "avano", "evano", "ivano",  # andàvano, avévano, arrìvano
    # verb forms that are always antepenult-stressed (added after measuring a real reader):
    "ebbero",  # avrèbbero, potrèbbero
    "assero", "essero", "issero", "assimo", "essimo",  # amàssero, avéssero, dormìssero, potéssimo
    "arono", "erono", "irono",  # trovàrono, credérono, uscìrono
)  # fmt: skip

# Endings where the stress falls on the i: psicologìa, fotografìa.
STRESSED_IA = (
    "logia", "logie", "grafia", "grafie", "sofia", "sofie", "fonia", "fonie",
    "patia", "patie", "fobia", "fobie", "crazia", "crazie", "metria", "metrie",
    "scopia", "scopie", "terapia", "terapie", "pedia", "pedie",
)  # fmt: skip

# Timbre: endings that tell whether the stressed e/o is open or closed. They apply only if the
# stress falls exactly on the ending's first e/o ("amóre" yes, "àncore" no).
TIMBRE_ENDINGS = {
    # closed e
    "mente": "é", "mento": "é", "menti": "é",  # lentaménte, moménto
    "ezza": "é", "ezze": "é",  # bellézza
    "ese": "é", "esi": "é",  # francése, paése
    "evole": "é", "evoli": "é",  # piacévole
    "ebbe": "é", "ebbero": "é",  # sarébbe
    "eva": "é", "evi": "é", "evo": "é", "evano": "é",  # avéva
    "essero": "é", "essimo": "é", "erono": "é",  # avéssero, potéssimo, credérono
    "ete": "é", "ere": "é",  # avéte, vedére
    # open e
    "estra": "è", "estre": "è", "estro": "è", "estri": "è",  # finèstra, maèstro
    "erra": "è", "erre": "è",  # guèrra
    "edia": "è", "edie": "è", "edio": "è",  # sèdia, rimèdio
    "ezia": "è", "ezie": "è",  # Venèzia
    "erico": "è", "erica": "è", "erici": "è", "eriche": "è",  # amèrica, numèrico
    "edico": "è", "edica": "è", "edici": "è", "ediche": "è",  # mèdico
    "ente": "è", "enti": "è", "enza": "è", "enze": "è", "ento": "è", "enta": "è",  # dènte
    "endo": "è",  # facèndo
    "ello": "è", "ella": "è", "elli": "è", "elle": "è",  # castèllo (but "quello" is in the dictionary)
    "ema": "è", "emi": "è",  # problèma
    "esimo": "è", "esima": "è", "esimi": "è", "esime": "è",  # ventèsimo
    # closed o
    "ore": "ó", "ori": "ó",  # amóre, colóri
    "oso": "ó", "osa": "ó", "osi": "ó", "ose": "ó",  # famóso
    "one": "ó", "oni": "ó",  # azióne
    "oce": "ó", "oci": "ó",  # vóce
    "ondo": "ó", "onda": "ó", "ondi": "ó", "onde": "ó",  # móndo
    "ogno": "ó", "ogni": "ó",  # sógno
    "orno": "ó", "orni": "ó",  # giórno
    # open o
    "oggia": "ò", "oggio": "ò", "oggi": "ò", "ogge": "ò",  # piòggia, òggi
    "oco": "ò", "oca": "ò", "ochi": "ò", "oche": "ò",  # giòco (but "poco" is in the dictionary)
    "orio": "ò", "oria": "ò", "orie": "ò",  # stòria
    "ologo": "ò", "ologa": "ò", "ologi": "ò", "ologhe": "ò",  # psicòlogo
}  # fmt: skip
# From the longest ending to the shortest: "-mente" must win over "-ente".
_SORTED_ENDINGS = sorted(TIMBRE_ENDINGS, key=len, reverse=True)

TIMBRE_NAME = {"é": "closed e", "è": "open e", "ó": "closed o", "ò": "open o"}

# Accents often written wrong: "perchè" is written (and said) "perché".
FINAL_FIXES = (("chè", "ché"), ("trè", "tré"))


@dataclass(frozen=True)
class Decision:
    word: str  # the word with the accent written (without, if it is unstressed)
    rule: str  # why the stress went there
    syllables: int  # how many syllables the word has
    timbre: str = ""  # if the stress is on e/o: why open or closed


def nuclei(word: str) -> list[int]:
    """The positions of the "full" vowels, the ones that form a syllable.

    Each syllable has exactly one full vowel, so counting them counts the syllables.
    An i or a u does NOT form a syllable next to another vowel:
      - before a vowel:     "piano", "uomo", "ciao"
      - after a, e or o:    "mai", "auto", "poi"
    Vowels with a written accent always form a syllable.
    """
    base = strip_accents(word)
    positions = []
    for k, ch in enumerate(base):
        if ch not in VOWELS:
            continue
        accented = word[k] in ACCENTED
        before = base[k - 1] if k > 0 else ""
        after = base[k + 1] if k + 1 < len(base) else ""
        if not accented and ch in WEAK_VOWELS and (after in VOWELS or before in STRONG_VOWELS):
            continue
        positions.append(k)
    return positions


def timbre(word: str, k: int) -> tuple[str, str]:
    """For the stressed e/o at position k: the letter with the right accent, and the reason."""
    vowel = word[k]
    before = word[k - 1] if k > 0 else ""
    if vowel == "e" and before == "i":
        return "è", "ie: open e (piede, cielo)"
    if vowel == "o" and before == "u" and word[k - 2 : k - 1] != "q":
        return "ò", "uo: open o (buono, uomo)"
    for final in _SORTED_ENDINGS:
        first_eo = next(i for i, c in enumerate(final) if c in "eo")
        if word.endswith(final) and len(word) - len(final) + first_eo == k:
            letter = TIMBRE_ENDINGS[final]
            return letter, f"ending -{final}: {TIMBRE_NAME[letter]}"
    open_ = "è" if vowel == "e" else "ò"
    after = word[k + 1] if k + 1 < len(word) else ""
    if before in STRONG_VOWELS or after in VOWELS:
        return open_, "hiatus: a stressed e/o next to another vowel is open (idea, poi)"
    if vowel == "o" and k == len(word) - 1 and len(nuclei(word)) == 1:
        return "ò", "monosyllable in -o: open (ho, so, no)"
    return WITH_ACCENT[vowel], "unknown timbre: choosing the closed one"


def _place_accent(word: str, k: int) -> tuple[str, str]:
    if word[k] in "eo":
        letter, reason = timbre(word, k)
    else:
        letter, reason = WITH_ACCENT[word[k]], ""
    return word[:k] + letter + word[k + 1 :], reason


@cache
def _read_list(name: str) -> dict[str, str]:
    """Reads a list of accented words: word without accents → accented word."""
    entries = {}
    for row in (DATA / name).read_text(encoding="utf-8").splitlines():
        row = row.split("#")[0].strip()
        if row:
            word = normalize(row)
            entries[strip_accents(word)] = word
    return entries


def dictionary() -> dict[str, str]:
    return _read_list("stress.txt")


# ---------------------------------------------------------------------------------------
# Numbers written in words
# ---------------------------------------------------------------------------------------
# How each number piece is said on its own (see letters.NUMBER_PIECES). In a compound number
# the stress is that of the last piece: "duemilaventisei" like "sèi", "centotrenta" like "trénta".
NUMBER_PIECE_STRESS = {
    "uno": "ùno", "un": "ùn", "due": "dùe", "tre": "tré", "quattro": "quàttro", "cinque": "cìnque",
    "sei": "sèi", "sette": "sètte", "otto": "òtto", "nove": "nòve", "dieci": "dièci",
    "undici": "ùndici", "dodici": "dódici", "tredici": "trédici", "quattordici": "quattòrdici",
    "quindici": "quìndici", "sedici": "sédici", "diciassette": "diciassètte", "diciotto": "diciòtto",
    "diciannove": "diciannòve", "venti": "vénti", "trenta": "trénta", "quaranta": "quarànta",
    "cinquanta": "cinquànta", "sessanta": "sessànta", "settanta": "settànta", "ottanta": "ottànta",
    "novanta": "novànta", "cento": "cènto", "mille": "mìlle", "mila": "mìla", "milione": "milióne",
    "milioni": "milióni", "miliardo": "miliàrdo", "miliardi": "miliàrdi",
}  # fmt: skip

# ---------------------------------------------------------------------------------------
# Pronouns attached to the end of a verb (enclitics): "chiàma" + "mi" = "chiàmami"
# ---------------------------------------------------------------------------------------
# The stress stays where it is in the verb alone. The "penultimate syllable" rule would get it
# wrong (chiamàmi, telefonàmi, dimmèlo). But it must be used with care: many ordinary words end
# like a pronoun ("amici", "catene", "Atene"), so it only applies to recognizable verb forms:
# gerunds, plural imperatives, one-syllable imperatives and a list of common imperatives
# (resources/imperatives.txt).

CLITICS = ("mi", "ti", "ci", "vi", "si", "lo", "la", "li", "le", "ne", "gli")
DOUBLED_CLITICS = tuple(a + b for a in ("me", "te", "ce", "ve", "se", "glie") for b in ("lo", "la", "li", "le", "ne"))
_CHAINS = sorted(DOUBLED_CLITICS + CLITICS, key=len, reverse=True)  # "melo" before "lo"
MONOSYLLABIC_IMPERATIVES = {"da": "dà", "di": "dì", "fa": "fà", "sta": "stà", "va": "và"}  # dàmmi, dìmmelo


def imperatives() -> dict[str, str]:
    return _read_list("imperatives.txt")


def verb_with_pronouns(word: str) -> str | None:
    """If the word is a verb with pronouns attached at the end, returns it stressed like the
    verb alone ("guardandolo" → "guardàndolo"). Otherwise None."""
    divisions = [(word[: -len(c)], c) for c in _CHAINS if word.endswith(c) and len(word) > len(c) + 1]
    for verb, chain in divisions:
        only_ne = chain == "ne"  # "tendone", "catene", "Atene": needs long verbs
        # 1. one-syllable imperatives, with the consonant doubled: dàmmi, dìmmelo, vàttene
        if verb[:-1] in MONOSYLLABIC_IMPERATIVES and verb[-1] == chain[0]:
            return MONOSYLLABIC_IMPERATIVES[verb[:-1]] + verb[-1] + chain
        syllables = len(nuclei(verb))
        # 2. gerund: guardàndolo, prendèndosi
        # 3. plural imperative: guardàtelo, prendétemi (before the list: "guardatelo" is more
        #    often "guardàte + lo" than "guàrda + te + lo")
        if verb.endswith(("ando", "endo", "ate", "ete", "ite")) and syllables >= 2 and (not only_ne or syllables >= 3):
            return place_stress(verb).word + chain
    for verb, chain in divisions:
        # 4. common imperatives from the list: chiàmami, telèfonami. Never "ti" or "vi" alone:
        #    "fermati", "chiamavi" are also participles and imperfects (fermàti, chiamàvi).
        if verb in imperatives() and chain not in ("ti", "vi"):
            return imperatives()[verb] + chain
    return None


def _fix_written_accent(word: str) -> str:
    for wrong, right in FINAL_FIXES:
        if word.endswith(wrong):
            return word[: -len(wrong)] + right
    return {"sè": "sé", "nè": "né"}.get(word, word)


def place_stress(word: str, *, rules: bool = True, use_dictionary: bool = True) -> Decision:
    """Decides where the stress falls (and the timbre). With rules=False it only uses the
    penultimate syllable."""
    word = normalize(word)
    positions = nuclei(word)
    n = len(positions)

    if has_accent(word):
        return Decision(_fix_written_accent(word), "accent already written", n)
    if use_dictionary and word in dictionary():
        return Decision(dictionary()[word], "from the dictionary", n)
    if n == 0:
        return Decision(word, "no vowel", 0)

    def decide(k: int, rule: str, syllables: int = n) -> Decision:
        accented, reason = _place_accent(word, k) if rules else (
            word[:k] + WITH_ACCENT[word[k]] + word[k + 1 :], ""
        )  # fmt: skip
        return Decision(accented, rule, syllables, reason)

    if rules:
        pieces = number_pieces(word)
        if pieces and pieces[-1] in NUMBER_PIECE_STRESS and pieces != ["un"]:  # "un" alone is the article, unstressed
            last = pieces[-1]
            return Decision(word[: -len(last)] + NUMBER_PIECE_STRESS[last],
                            "number: the stress of its last piece (venti + sèi)", n)  # fmt: skip
        with_pronouns = verb_with_pronouns(word) if n >= 2 else None
        if with_pronouns:
            return Decision(with_pronouns, "pronouns attached to the verb: the verb keeps its stress", n)
        vowels = [k for k, ch in enumerate(word) if ch in VOWELS]
        if (
            len(vowels) == 2
            and vowels[1] == vowels[0] + 1
            and word[vowels[0]] in WEAK_VOWELS
            and word[vowels[0] - 1 : vowels[0]] != "q"
        ):
            return decide(vowels[0], "hiatus: only two vowels, the first is a stressed i/u", 2)
        if n == 1 and word in UNSTRESSED_WORDS:
            return Decision(word, "unstressed monosyllable: leans on the next word", 1)
        if word.endswith(STRESSED_IA):
            return decide(len(word) - 2, "ending -ìa (-logia, -grafia…)")
        if n >= 3 and word.endswith(ANTEPENULT_ENDINGS):
            return decide(positions[-3], "antepenult ending: third-to-last syllable")

    if n == 1:
        return decide(positions[0], "monosyllable", 1)
    return decide(positions[-2], "plain word: penultimate syllable")


# ---------------------------------------------------------------------------------------
# Check: how many words of the exam list do we get right?
# ---------------------------------------------------------------------------------------


def _accent_position(word: str) -> int | None:
    return next((k for k, ch in enumerate(word) if ch in ACCENTED), None)


def verify(name: str = "stress_check.txt") -> dict:
    """Compares our decisions with a list of words whose stress we know.

    Measures two separate things: the POSITION of the stress, and the TIMBRE of stressed e/o
    (only for the words where the position is right).
    """
    exam = _read_list(name)
    levels = {
        'only "penultimate syllable"': dict(rules=False, use_dictionary=False),
        "+ special rules": dict(rules=True, use_dictionary=False),
        "+ dictionary": dict(rules=True, use_dictionary=True),
    }
    results = {}
    for level_name, options in levels.items():
        errors = []
        for written, correct in exam.items():
            decision = place_stress(written, **options)
            if _accent_position(decision.word) != _accent_position(correct):
                errors.append((written, decision, correct))
        results[level_name] = errors

    tried_timbres, timbre_errors = 0, []
    for written, correct in exam.items():
        k = _accent_position(correct)
        decision = place_stress(written)
        if k is None or correct[k] not in "èéòó" or _accent_position(decision.word) != k:
            continue
        tried_timbres += 1
        if decision.word[k] != correct[k]:
            timbre_errors.append((written, decision, correct))

    copied = sorted(set(exam) & set(dictionary()))
    return {
        "total": len(exam),
        "levels": results,
        "tried_timbres": tried_timbres,
        "timbre_errors": timbre_errors,
        "copied": copied,
    }


def _print_check() -> None:
    r = verify()
    total = r["total"]
    print(f"Stress check on {total} words (resources/stress_check.txt)\n")
    print("POSITION")
    for level_name, errors in r["levels"].items():
        correct_ones = total - len(errors)
        print(f"  {level_name:<27} {correct_ones:>3}/{total}   {correct_ones / total:.0%}")
    tried, wrong_ones = r["tried_timbres"], len(r["timbre_errors"])
    print("\nTIMBRE of e/o (where the position is right)")
    print(f"  {'open or closed':<27} {tried - wrong_ones:>3}/{tried}   {(tried - wrong_ones) / tried:.0%}")
    if r["copied"]:
        print(f"\n  WARNING: {len(r['copied'])} exam words are also in the dictionary.")
        print("  The score is inflated:", ", ".join(r["copied"]))
    errors = list(r["levels"].values())[-1]
    if errors:
        print("\nWrong position:")
        for written, decision, correct in errors:
            print(f"  {written:<13} → {decision.word:<13} right: {correct:<13} ({decision.rule})")
    if r["timbre_errors"]:
        print("\nWrong timbre:")
        for written, decision, correct in r["timbre_errors"]:
            print(f"  {written:<13} → {decision.word:<13} right: {correct:<13} ({decision.timbre})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m aria.stress", description="Decides where the stress of a word falls."
    )
    parser.add_argument("words", nargs="*", help="the words to stress (if none: interactive)")
    parser.add_argument("--verify", action="store_true", help="measure the rules on the exam list")
    args = parser.parse_args(argv)

    def show(word: str) -> None:
        d = place_stress(word)
        syllables = f"{d.syllables} {'syllable' if d.syllables == 1 else 'syllables'}"
        timbre_reason = f" · {d.timbre}" if d.timbre else ""
        print(f"  {word:<14} → {d.word:<14} {syllables:<11} · {d.rule}{timbre_reason}")

    if args.verify:
        _print_check()
    elif args.words:
        for word in args.words:
            show(word)
    else:
        print("Type a word (empty line to quit).")
        while True:
            try:
                word = input("> ").strip()
            except EOFError:
                break
            if not word:
                break
            show(word)


if __name__ == "__main__":
    main()
