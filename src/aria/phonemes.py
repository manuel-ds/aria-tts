"""Italian phonemizer: from letters to sounds.

Turns a written word (or sentence) into the sequence of phonemes to pronounce.

Reading a single word (transcribe_word) uses the stress only if it is written, as in a
pronunciation dictionary: "gàtto", "dòrme", "divàno". Reading a sentence
(transcribe_sentence) places it by itself, using aria.stress.

Written accents follow Italian spelling conventions:
    à ì ù   stressed vowel
    é ó     stressed closed e / o
    è ò     stressed open e / o
So words that already carry the accent ("città", "perché", "però") work right away.

Try:  uv run python -m aria.phonemes --explain "Ci vediàmo àlle òtto?"
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from dataclasses import dataclass, replace

from aria.stress import place_stress
from aria.letters import ACCENTED, VOWELS, number_pieces
from aria.normalize import normalize_text

# ---------------------------------------------------------------------------------------
# Pronunciation choices
# ---------------------------------------------------------------------------------------

# How is a single s between two vowels pronounced, as in "casa" or "rosa"?
#   "z" → voiced (northern pronunciation)      "s" → voiceless (central-southern pronunciation)
# Chosen by listening to Aria: voiced, as in the north.
INTERVOCALIC_S = "z"

# ...but in compound words the s that opens the second piece stays voiceless, as when the
# piece is a word on its own: "sta|sera" like "sera", "venti|sei" like "sei". The north does
# this too. Here the compound words (| marks the boundary); numbers are recognized by
# `number_pieces`.
VOICELESS_S_COMPOUNDS = ("sta|sera", "gira|sol", "para|sol", "tocca|sana")

# Word beginnings with a voiced z /dz/ ("zero", "mezzo"...). All other z are taken as
# voiceless /ts/ ("zio", "pizza", "azione").
VOICED_Z = (
    "zer", "zon", "zanzar", "zain", "zel", "zebr", "zet", "zinc", "zenzer", "zucchero",
    "zaffir", "zigom", "zoo", "zodiac",
    "mezz", "azzurr", "romanz", "pranz", "brezz", "orz", "manz", "dozzin", "gazzett",
    "ozon", "bizantin",
)  # fmt: skip

# Word pieces that give a voiced z wherever they are: verbs in -izzare
# ("organizzare", "realizzato", "utilizzazione") always have /dz/.
VOICED_Z_PARTS = ("izzar", "izzat", "izzaz", "izzer", "izzand", "izzo", "izza", "izzi", "izze")
# ...but not these words, which have nothing to do with "-izza": "pizza", "stizza".
VOICELESS_Z_EXCEPTIONS = ("pizz", "stizz", "spizz", "schizz", "rizz", "guizz", "sprizz")

# Words where "gli" is not read /ʎ/ but hard g + l: "glicine", "negligente"...
HARD_GLI = ("glic", "glif", "negligen", "anglican", "gangli")

# ---------------------------------------------------------------------------------------
# Sets of letters and phonemes used by the rules
# ---------------------------------------------------------------------------------------

IPA_VOWELS = frozenset("ieɛaɔou")  # vowel phonemes
SOFTENING_VOWELS = frozenset("ei")  # before e/i, c and g become "soft"
VOICED_CONSONANTS = frozenset("bdglmnrv")  # before these, s becomes voiced
ALWAYS_LONG = frozenset({"ʃ", "ɲ", "ʎ", "ts", "dz"})  # after a vowel they are always long
PUNCTUATION = frozenset(",;:.!?…")

TIMBRE_NAME = {"ɛ": "open e", "e": "closed e", "ɔ": "open o", "o": "closed o"}

# Consonants that are always read the same way.
SIMPLE = {c: c for c in "bdfjklmnprtvw"}


# ---------------------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Phoneme:
    """One element of the sequence the model will read."""

    symbol: str  # IPA symbol ("tʃ"), or "|" or a punctuation mark
    stressed: bool = False  # vowels only: is this the stressed vowel of the word?
    long: bool = False  # long consonant, like the t in "gatto"

    def __str__(self) -> str:
        return ("ˈ" if self.stressed else "") + self.symbol + ("ː" if self.long else "")


@dataclass
class ReadingStep:
    """One step of the reading: which letters, which phonemes, by which rule."""

    letters: str
    phonemes: tuple[Phoneme, ...]  # empty if the letters are silent
    rule: str


@dataclass(frozen=True)
class _Letter:
    written: str  # as it appears in the text: "è"
    base: str  # without the accent: "e"
    accented: bool = False
    timbre: str = ""  # accented vowels only: "ɛ", "e", "a"...


def _split_letters(word: str) -> list[_Letter]:
    """Splits the word into letters, separating the base letter from its accent."""
    letters = []
    for ch in unicodedata.normalize("NFC", word.lower()):
        if ch in ACCENTED:
            base, timbre = ACCENTED[ch]
            letters.append(_Letter(ch, base, True, timbre))
        elif ch == "y":  # "yogurt": y is read as an i
            letters.append(_Letter(ch, "i"))
        elif "a" <= ch <= "z":
            letters.append(_Letter(ch, ch))
        # Digits, apostrophes and symbols are ignored: normalization takes care of them.
    return letters


# ---------------------------------------------------------------------------------------
# The reader: reads from left to right, as we would
# ---------------------------------------------------------------------------------------


def voiceless_s_in_compounds(word: str) -> set[int]:
    """Where, in the word without accents, the s's that open a piece of a compound word are."""
    pieces = number_pieces(word)
    if pieces and len(pieces) > 1:
        starts = [sum(len(p) for p in pieces[:k]) for k in range(len(pieces))]
        return {i for i, piece in zip(starts, pieces) if i and piece.startswith("s")}
    return {len(a) for a, b in (c.split("|") for c in VOICELESS_S_COMPOUNDS) if word.startswith(a + b)}


class _Reader:
    """Reads a word letter by letter, looking one or two letters ahead.

    Each rule looks at the current letter and its neighbours, decides which phonemes to
    produce and how many letters to "consume". The more specific rules ("sc" before e/i)
    are checked before the general ones ("s").
    """

    def __init__(self, word: str):
        self.letters = _split_letters(word)
        self.word = "".join(letter.base for letter in self.letters)  # without accents
        self.i = 0  # position of the letter being read
        self.steps: list[ReadingStep] = []
        self.double = ""  # first letter of a double, waiting for the second
        self.voiceless_s = voiceless_s_in_compounds(self.word)

    # --- tools -----------------------------------------------------------------------

    def base(self, k: int = 0) -> str:
        """The letter (without accent) k places from the current one; "" if outside the word."""
        j = self.i + k
        return self.letters[j].base if 0 <= j < len(self.letters) else ""

    def emit(self, n: int, *symbols: str, rule: str, stressed: bool = False) -> None:
        """Consumes n letters and produces the given phonemes (no phonemes = silent letters)."""
        written_letters = "".join(letter.written for letter in self.letters[self.i : self.i + n])
        phonemes = tuple(Phoneme(s, stressed) for s in symbols)
        if self.double:
            phonemes = (replace(phonemes[0], long=True),) + phonemes[1:]
            rule += " — double, so long"
        self.steps.append(ReadingStep(self.double + written_letters, phonemes, rule))
        self.double = ""
        self.i += n

    # --- reading ---------------------------------------------------------------------

    def read(self) -> list[ReadingStep]:
        while self.i < len(self.letters):
            if self.base() in VOWELS:
                self.vowel()
            else:
                self.consonant()
        self.lengthen_after_vowel()
        return self.steps

    def vowel(self) -> None:
        letter = self.letters[self.i]
        if letter.accented:
            name = TIMBRE_NAME.get(letter.timbre, letter.timbre)
            self.emit(1, letter.timbre, rule=f"stressed {name}", stressed=True)
        elif letter.base in ("i", "u") and self.base(1) in VOWELS:
            semivowel = "j" if letter.base == "i" else "w"
            self.emit(
                1, semivowel, rule=f"unstressed {letter.base} before a vowel: semivowel"
            )
        elif letter.base in ("e", "o"):
            self.emit(1, letter.base, rule=f"unstressed {letter.base}: always closed")
        else:
            self.emit(1, letter.base, rule="vowel")

    def consonant(self) -> None:
        c, after, after2 = self.base(), self.base(1), self.base(2)

        # Two equal consonants (or the "cq" of "acqua"): the first is not read on its own,
        # it makes the following consonant long.
        if c == after or (c == "c" and after == "q"):
            self.double = self.letters[self.i].written
            self.i += 1
            return

        if c == "h":
            self.emit(1, rule="h: silent")

        elif c == "c":
            if after == "h":
                self.emit(2, "k", rule="ch: hard c")
            elif after in SOFTENING_VOWELS:
                self.emit(1, "tʃ", rule="c before e/i: soft c")
                self.silent_i()
            else:
                self.emit(1, "k", rule="c: hard")

        elif c == "g":
            if after == "h":
                self.emit(2, "ɡ", rule="gh: hard g")
            elif after == "l" and after2 == "i" and not any(p in self.word for p in HARD_GLI):
                self.emit(2, "ʎ", rule="gli: a single sound")
                self.silent_i()
            elif after == "n":
                self.emit(2, "ɲ", rule="gn: a single sound")
                self.silent_i()
            elif after in SOFTENING_VOWELS:
                self.emit(1, "dʒ", rule="g before e/i: soft g")
                self.silent_i()
            else:
                self.emit(1, "ɡ", rule="g: hard")

        elif c == "s":
            if after == "c" and after2 in SOFTENING_VOWELS:
                self.emit(2, "ʃ", rule="sc before e/i: a single sound")
                self.silent_i()
            elif after in VOICED_CONSONANTS:
                self.emit(1, "z", rule="s before a voiced consonant: becomes voiced")
            elif self.i in self.voiceless_s:
                self.emit(1, "s", rule="s at the start of a piece of a compound word (sta-sera, venti-sei): voiceless")
            elif self.base(-1) in VOWELS and after in VOWELS:
                self.emit(1, INTERVOCALIC_S, rule="single s between vowels: see INTERVOCALIC_S")
            else:
                self.emit(1, "s", rule="s: voiceless")

        elif c == "z":
            if self.word.startswith(VOICED_Z):
                self.emit(1, "dz", rule="voiced z: the word is in the VOICED_Z list")
            elif any(p in self.word for p in VOICED_Z_PARTS) and not any(
                p in self.word for p in VOICELESS_Z_EXCEPTIONS
            ):
                self.emit(1, "dz", rule="voiced z: verb in -izzare (VOICED_Z_PARTS)")
            else:
                self.emit(1, "ts", rule="z: voiceless (the most common case)")

        elif c == "q":
            self.emit(1, "k", rule="q: read as a hard c")

        elif c == "x":
            self.emit(1, "k", "s", rule="x: read ks")

        else:
            self.emit(1, SIMPLE[c], rule=f"{c}: read as it is")

    def silent_i(self) -> None:
        """After a soft sound, an unstressed i followed by a vowel is only there in writing.

        It happens in "ciao", "giallo", "figlio", "scienza": the i is not pronounced.
        """
        if self.base() == "i" and not self.letters[self.i].accented and self.base(1) in VOWELS:
            self.emit(1, rule="i after a soft sound, before a vowel: silent")

    def lengthen_after_vowel(self) -> None:
        """ʃ ɲ ʎ ts dz after a vowel are always long, even when written with one letter.

        Examples: pesce → p e ʃː e,  bagno → b a ɲː o,  azione → a tsː j o n e.
        This rule runs at the end, when the whole word has been read.
        """
        previous = ""
        for step in self.steps:
            if not step.phonemes:
                continue
            first = step.phonemes[0]
            if first.symbol in ALWAYS_LONG and not first.long and previous in IPA_VOWELS:
                step.phonemes = (replace(first, long=True),) + step.phonemes[1:]
                step.rule += " — always long after a vowel"
            previous = step.phonemes[-1].symbol


# ---------------------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------------------


def explain_word(word: str) -> list[ReadingStep]:
    """Transcribes a word, returning the rule used at each step too."""
    return _Reader(word).read()


def transcribe_word(word: str) -> list[Phoneme]:
    """Transcribes a word into phonemes."""
    return [phoneme for step in explain_word(word) for phoneme in step.phonemes]


_PIECES = re.compile(r"[a-zàáèéìíòóùú']+|[,;:.!?…]")


def split_sentence(text: str) -> list[str]:
    """Splits the text into words and punctuation marks.

    Words joined by an apostrophe ("l'acqua") stay a single piece, because they are
    pronounced together.
    """
    text = unicodedata.normalize("NFC", text.lower()).replace("’", "'").replace("...", "…")
    return [piece.strip("'") for piece in _PIECES.findall(text) if piece.strip("'")]


def stress_piece(piece: str) -> str:
    """Places the stress in a piece with apostrophes ("l'acqua" → "l" + "àcqua").

    The parts before an apostrophe ("l'", "dell'", "anch'") lean on the following word and
    have no stress of their own: only the last part gets it. "anch'io" → "anchìo".
    """
    parts = [part for part in piece.split("'") if part]
    return "".join(parts[:-1]) + place_stress(parts[-1]).word if parts else ""


def transcribe_sentence(
    text: str, auto_stress: bool = True, normalize: bool = True
) -> list[Phoneme]:
    """Transcribes a sentence. Puts "|" between two words; punctuation stays as a symbol.

    First numbers, dates and acronyms are rewritten in words (aria.normalize), then
    the stress of each word is decided by aria.stress.
    """
    if normalize:
        text = normalize_text(text)
    phonemes: list[Phoneme] = []
    for piece in split_sentence(text):
        if piece in PUNCTUATION:
            phonemes.append(Phoneme(piece))
            continue
        if phonemes and phonemes[-1].symbol not in PUNCTUATION:
            phonemes.append(Phoneme("|"))
        word = stress_piece(piece) if auto_stress else piece
        phonemes.extend(transcribe_word(word))
    return phonemes


def format_phonemes(phonemes: list[Phoneme]) -> str:
    """Makes a phoneme sequence readable: "ɡ ˈa tː o"."""
    return " ".join(str(phoneme) for phoneme in phonemes)


# ---------------------------------------------------------------------------------------
# Command line:  uv run python -m aria.phonemes [--explain] [--inventory] [text]
# ---------------------------------------------------------------------------------------


def _print_explanation(text: str, auto_stress: bool) -> None:
    normalized = normalize_text(text)
    if normalized != text.strip():
        print(f"normalized text: {normalized}\n")
    for piece in split_sentence(normalized):
        if piece in PUNCTUATION:
            continue
        word = piece
        if auto_stress:
            decisions = [place_stress([p for p in piece.split("'") if p][-1])]
            word = stress_piece(piece)
            reasons = " + ".join(
                d.rule + (f"; {d.timbre}" if d.timbre else "") for d in decisions if d.syllables
            )
            print(f"{piece} → {word}   (stress: {reasons})")
        else:
            print(piece)
        for step in explain_word(word):
            phonemes = " ".join(str(f) for f in step.phonemes) or "—"
            print(f"  {step.letters:<4} → {phonemes:<5} {step.rule}")
    print()


def _print_inventory() -> None:
    from aria.inventory import INVENTORY, SPECIAL

    for kind in ("vowel", "semivowel", "consonant"):
        print(f"\n{kind.upper()}S")
        for f in INVENTORY:
            if f.kind == kind:
                print(f"  {f.symbol:<3} {f.name:<14} {f.example}")
    print("\nSPECIAL SYMBOLS")
    for symbol, description in SPECIAL.items():
        print(f"  {symbol:<3} {description}")


def _process(text: str, explain: bool, auto_stress: bool) -> None:
    if explain:
        _print_explanation(text, auto_stress)
    print(format_phonemes(transcribe_sentence(text, auto_stress)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m aria.phonemes", description="Transcribes Italian text into phonemes."
    )
    parser.add_argument("text", nargs="*", help="the sentence to transcribe (if none: interactive mode)")
    parser.add_argument("-s", "--explain", action="store_true", help="show the rule used for each letter")
    parser.add_argument("-i", "--inventory", action="store_true", help="show the list of phonemes")
    parser.add_argument(
        "-n", "--no-stress", action="store_true", help="don't place the stress automatically"
    )
    args = parser.parse_args(argv)
    automatic = not args.no_stress

    if args.inventory:
        _print_inventory()
    elif args.text:
        _process(" ".join(args.text), args.explain, automatic)
    else:
        print("Type a word or a sentence (empty line to quit).")
        while True:
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if not text:
                break
            _process(text, args.explain, automatic)


if __name__ == "__main__":
    main()
