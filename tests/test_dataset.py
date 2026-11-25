import numpy as np

from aria.dataset import ctc_align, edit_distance, durations, sequence


def test_sequence_keeps_phonemes_and_letters_together():
    phonemes, letters, mapping = sequence("Ci vediamo alle 8?")
    symbols = [str(f) for f in phonemes]
    assert letters == "ci|vediamo|alle|otto"
    assert symbols[0] == "|" and symbols[-1] == "?"
    assert len(mapping) == len(phonemes)
    # every letter (except the separators) belongs to some phoneme
    covered = {i for m in mapping for i in m}
    assert covered == {i for i, c in enumerate(letters) if c != "|"}


def test_silent_letters_go_to_the_nearby_phoneme():
    phonemes, letters, mapping = sequence("hanno")
    assert [str(f) for f in phonemes] == ["|", "ˈa", "nː", "o", "|"]
    assert mapping[1] == [0, 1]  # the silent h goes with the following a
    phonemes, letters, mapping = sequence("ciao")
    assert mapping[1] == [0, 1]  # the silent i goes with the preceding soft c


def test_ctc_finds_where_each_letter_starts():
    # 6 frames: blank, blank, letter 1, blank, letter 2, blank
    logp = np.full((6, 3), -10.0)
    for t, label_class in enumerate([0, 0, 1, 0, 2, 0]):
        logp[t, label_class] = 0.0
    starts, _ = ctc_align(logp, [1, 2], empty=0)
    assert starts.tolist() == [2, 4]


def test_ctc_with_a_long_sentence():
    # 100 letters: more than 127 states, the limit that once caused a bug
    target = [1 + (i % 5) for i in range(100)]
    logp = np.full((300, 6), -10.0)
    for i, c in enumerate(target):
        logp[3 * i, c] = 0.0
        logp[3 * i + 1, 0] = logp[3 * i + 2, 0] = 0.0
    starts, _ = ctc_align(logp, target, empty=0)
    assert starts.tolist() == [3 * i for i in range(100)]


def test_edit_distance():
    assert edit_distance("casa", "cassa") == 1
    assert edit_distance("ciao", "ciao") == 0


def test_durations_cover_the_whole_clip():
    phonemes, letters, mapping = sequence("casa")  # | k a z a |
    symbols = [str(f) for f in phonemes]
    energy = np.full(60, -20.0)
    energy[:5] = energy[45:] = -80.0  # silence at the start and at the end
    letter_starts = np.array([3, 8, 13, 18])  # in 20 ms frames
    d = durations(letter_starts, mapping, symbols, energy)
    assert sum(d) == 60
    assert d[0] == 6  # the initial silence goes to the initial "|"
    assert d[-1] > 0  # and the final one to the final "|"
    assert all(x >= 1 for x, m in zip(d, mapping) if m)
