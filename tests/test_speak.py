from types import SimpleNamespace

from aria.phonemes import transcribe_sentence
from aria.speak import TAIL, add_clause_breaths, default_tail, demo_sentences, model_phonemes, split_sentences


def test_every_demo_sentence_can_be_read():
    sentences = demo_sentences()
    assert len(sentences) >= 20 and len(set(sentences)) == len(sentences)
    for sentence in sentences:
        assert transcribe_sentence(sentence), sentence
        assert model_phonemes(sentence)[0] == "|"


def test_the_demo_picks_as_many_as_you_ask_at_random():
    assert len(demo_sentences(6, seed=1)) == 6
    assert demo_sentences(6, seed=1) == demo_sentences(6, seed=1)
    assert demo_sentences(6, seed=1) != demo_sentences(6, seed=2)
    assert len(demo_sentences(1000)) == len(demo_sentences())


def test_the_tail_is_only_for_m_ailabs_models():
    assert default_tail(SimpleNamespace(c=SimpleNamespace(sr=16000))) == TAIL  # M-AILABS: endings cut off
    assert default_tail(SimpleNamespace(c=SimpleNamespace(sr=24000))) == 0.0  # Aria ends by herself


def test_split_sentences_and_clause_breaths():
    assert split_sentences("Ciao! Come stai? Tutto bene.") == ["Ciao!", "Come stai?", "Tutto bene."]
    # Short clauses stay untouched
    assert add_clause_breaths("Fuori piove e il cielo è grigio.") == "Fuori piove e il cielo è grigio."
    # Long comma-free clauses get a soft breath before coordinated clause starters
    long_clause = "ma fuori la strada era completamente vuota e il lampione in fondo al vicolo continuava a spegnersi"
    assert ", e il lampione" in add_clause_breaths(long_clause)
