"""How do we know our measuring tools work?

We try them on sounds built on purpose, whose answer we already know.
"""

import numpy as np
import pytest

from aria import audio

SR = 16000


def comb(f0: float, seconds: float = 1.0) -> np.ndarray:
    """A "buzz": the sum of the first harmonics of f0, all equal. The harmonic comb."""
    t = np.arange(int(SR * seconds)) / SR
    return 0.1 * sum(np.sin(2 * np.pi * f0 * h * t) for h in range(1, 20) if f0 * h < SR / 2)


@pytest.mark.parametrize("f0", [90.0, 120.0, 200.0, 300.0])
def test_pitch_of_a_comb(f0):
    estimate, voiced = audio.pitch(comb(f0), SR)
    center = estimate[10:-10]  # the clip's edges are less reliable
    assert voiced[10:-10].all()
    assert np.median(center) == pytest.approx(f0, rel=0.01)


def test_noise_has_no_pitch():
    noise = np.random.default_rng(0).normal(0, 0.1, SR)
    _, voiced = audio.pitch(noise, SR)
    assert voiced.mean() < 0.1


def test_same_frames_for_every_measurement():
    x = comb(120.0, 0.73)
    n = 1 + len(x) // audio.STEP
    assert len(audio.pitch(x, SR)[0]) == n
    assert len(audio.energy_db(x)) == n
    assert len(audio.stft(x)) == n


def test_the_spectrum_peaks_at_the_right_frequency():
    t = np.arange(SR) / SR
    sine = np.sin(2 * np.pi * 1000 * t)
    spectrum = np.abs(audio.stft(sine)).mean(axis=0)
    peak = audio.frequencies(SR)[np.argmax(spectrum)]
    assert peak == pytest.approx(1000, abs=SR / audio.N_FFT)


def test_the_envelope_is_smooth():
    """The envelope must follow the overall shape, not the teeth of the comb."""
    spectrum = audio.stft(comb(120.0))[50]
    curve = audio.to_db(audio.envelope(spectrum))
    assert len(curve) == len(spectrum)
    assert np.abs(np.diff(curve, 2)).max() < np.abs(np.diff(audio.to_db(spectrum), 2)).max() / 5


def test_wav_round_trip(tmp_path):
    x = comb(150.0, 0.2)
    x = 0.5 * x / np.abs(x).max()  # a WAV only holds values between -1 and 1
    audio.write_wav(tmp_path / "prova.wav", x, SR)
    spoken, sr = audio.read_wav(tmp_path / "prova.wav")
    assert sr == SR
    assert np.abs(spoken - x).max() < 1e-3


def test_a_slightly_breathy_vowel_stays_voiced():
    """With only the strict threshold (0.15) a slightly breathy voice became "voiceless", that
    is whispered: now it counts as voiced, and the pitch stays right. Pure noise stays voiceless."""
    sr = 16000
    t = np.arange(sr) / sr
    rng = np.random.default_rng(0)
    comb = sum(np.cos(2 * np.pi * 120 * k * t) / k for k in range(1, 30))
    breathy = 0.3 * comb / np.abs(comb).max() + 0.045 * rng.standard_normal(sr)
    f0, voiced = audio.pitch(breathy, sr)
    assert voiced.mean() > 0.9 and abs(np.median(f0[voiced]) - 120) < 2
    assert audio.pitch(breathy, sr, voice_threshold=0.15)[1].mean() < 0.1  # the old measurement
    assert audio.pitch(0.1 * rng.standard_normal(sr), sr)[1].mean() < 0.05
