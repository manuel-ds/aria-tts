"""Dataset preparation also works at 24 kHz: 10 ms frames, 0.1 s margins."""

import numpy as np

from aria import audio
from aria.dataset import trim_and_normalize


def sound_with_silences(sr: int) -> np.ndarray:
    t = np.arange(sr) / sr
    voice = 0.3 * np.sin(2 * np.pi * 200 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    silence = np.zeros(sr // 2)
    return np.concatenate([silence, voice, silence]).astype(np.float32)


def test_trimming_leaves_a_0_1_second_margin_at_any_sample_rate():
    for sr in (16000, 24000):
        y = trim_and_normalize(sound_with_silences(sr), sr)
        assert abs(len(y) / sr - 1.2) < 0.05, (sr, len(y) / sr)  # the energy window widens it by ~25 ms


def test_pitch_and_energy_have_the_same_frames_at_24_khz():
    x = sound_with_silences(24000)
    f0, voiced = audio.pitch(x, 24000)
    energy = audio.energy_db(x, sr=24000)
    assert len(f0) == len(voiced) == len(energy) == 1 + len(x) // 240
    assert abs(np.median(f0[voiced]) - 200) < 3
