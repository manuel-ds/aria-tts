"""Does the synthesizer play what we ask for? We check it with the measuring tools of aria.audio."""

import numpy as np
import pytest
import torch

from aria import audio
from aria import synth as s

T = 81  # frames: 0.8 seconds
N = (T - 1) * s.STEP


def flat_envelope(volume: float = 0.01) -> torch.Tensor:
    cep = torch.zeros(T, s.N_CEP)
    cep[:, 0] = np.log(volume)
    return cep


def test_an_envelope_with_only_c0_is_flat():
    cep = torch.zeros(1, s.N_CEP)
    cep[0, 0] = np.log(2.0)
    amplitudes = s.curve(cep, torch.linspace(0, 8000, 50))
    assert torch.allclose(amplitudes, torch.full_like(amplitudes, np.log(2.0)), atol=1e-5)


def test_to_samples_interpolates_between_frames():
    values = torch.tensor([0.0, 1.0, 2.0])
    samples = s.to_samples(values, 2 * s.STEP + 1)
    assert samples[0] == 0 and samples[s.STEP // 2] == pytest.approx(0.5) and samples[-1] == 2


@pytest.mark.parametrize("shape", [(7,), (7, 5)])
@pytest.mark.parametrize("n", [3 * s.STEP + 17, 7 * s.STEP, 7 * s.STEP + 40])
def test_to_samples_is_the_same_as_reading_at_every_sample(shape, n):
    """The fast stretching gives exactly the samples of the general `at_positions`."""
    values = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    grid = torch.arange(n, dtype=torch.float64) / s.STEP
    assert torch.allclose(s.to_samples(values, n), s.at_positions(values, grid), atol=1e-6)


@pytest.mark.parametrize("f0", [100.0, 140.0, 220.0])
def test_the_comb_has_the_right_pitch(f0):
    """Play a comb and measure it with our pitch tracker."""
    y = s.harmonics(torch.full((T,), f0), flat_envelope(), N).numpy()
    measured, voiced = audio.pitch(y, s.SR)
    assert voiced[5:-5].all()
    assert np.median(measured[5:-5]) == pytest.approx(f0, rel=0.01)


def test_the_combs_teeth_are_at_the_right_frequencies():
    y = s.harmonics(torch.full((T,), 125.0), flat_envelope(), N).numpy()
    spectrum = np.abs(audio.stft(y)).mean(axis=0)
    f = audio.frequencies(s.SR)
    for k in (1, 2, 3, 10):
        near = (f > 125 * k - 40) & (f < 125 * k + 40)
        assert f[near][np.argmax(spectrum[near])] == pytest.approx(125 * k, abs=16)


def test_noise_has_no_pitch():
    y = s.synthesize(torch.full((T,), 120.0), torch.zeros(T), flat_envelope(), flat_envelope()).numpy()
    _, voiced = audio.pitch(y, s.SR)
    assert voiced.mean() < 0.1


def test_analysis_and_synthesis_find_a_known_sound_again():
    """Build a sound with known parameters, analyze it and play it again."""
    cep = flat_envelope(0.05)
    cep[:, 1] = 0.6  # an envelope with more energy in the lows
    cep_noise = cep.clone()
    cep_noise[:, 0] -= 3  # same noise, quieter: only c0, the loudness, changes
    original = s.synthesize(torch.full((T,), 130.0), torch.ones(T), cep, cep_noise)
    p = s.analyze(original.numpy())
    rebuilt = p.render()
    assert np.median(p.f0[p.voiced]) == pytest.approx(130, rel=0.01)
    assert s.spectral_distance(rebuilt, original) < 0.5 * s.spectral_distance(
        torch.randn(N) * 0.05, original
    )


def test_the_gradient_reaches_the_envelopes():
    """The backward pass goes through the whole synthesizer: without it, no training."""
    cep_a = flat_envelope().requires_grad_()
    cep_r = flat_envelope().requires_grad_()
    target = s.synthesize(torch.full((T,), 150.0), torch.ones(T), flat_envelope(0.03), flat_envelope())
    sound = s.synthesize(torch.full((T,), 150.0), torch.ones(T), cep_a, cep_r)
    s.spectral_distance(sound, target).backward()
    assert torch.isfinite(cep_a.grad).all() and cep_a.grad.abs().sum() > 0
    assert torch.isfinite(cep_r.grad).all()


# --- minimum phase: the shift of the teeth -------------------------------------------------


def resonator(frequency: float = 500.0, r: float = 0.95) -> torch.Tensor:
    """The cepstrum of a real resonator (a hump at `frequency`): c_q = r^q · cos(ωq) / q."""
    q = torch.arange(1, s.N_CEP, dtype=torch.float64)
    cep = torch.zeros(s.N_CEP, dtype=torch.float64)
    cep[1:] = r**q * torch.cos(2 * np.pi * frequency / s.SR * q) / q
    return cep.float()


def test_a_flat_envelope_does_not_shift():
    assert torch.allclose(s.phase_shift(flat_envelope(), torch.linspace(0, 8000, 50)), torch.zeros(T, 50))
    with_it = s.harmonics(torch.full((T,), 130.0), flat_envelope(), N, min_phase=True)
    without_it = s.harmonics(torch.full((T,), 130.0), flat_envelope(), N, min_phase=False)
    assert torch.allclose(with_it, without_it, atol=1e-4)


def test_the_phase_shift_is_that_of_a_real_resonator():
    """A resonator H(z) = 1 / ((1 − p·z⁻¹)(1 − p̄·z⁻¹)) is a physical minimum-phase filter:
    its phase can be computed exactly, and our formula must find it again."""
    r, w0 = 0.95, 2 * np.pi * 500 / s.SR
    f = np.linspace(50, 7950, 80)
    z = np.exp(-1j * 2 * np.pi * f / s.SR)
    p = r * np.exp(1j * w0)
    real = np.angle(1 / ((1 - p * z) * (1 - np.conj(p) * z)))
    ours = s.phase_shift(resonator()[None], torch.tensor(f, dtype=torch.float32))[0].numpy()
    difference = np.angle(np.exp(1j * (ours - real)))  # compare angles, up to whole turns
    assert np.abs(difference).max() < 0.1


def test_with_minimum_phase_the_sound_comes_after_the_click():
    """The "drum": the energy comes right after each vocal-fold click, not before.
    Without the shift the click is symmetric: as much energy before as after."""
    f0, period = 100.0, 160  # a click every 160 samples, when the phase goes back to zero
    cep = resonator().repeat(T, 1)
    cep[:, 0] = np.log(0.01)

    def before_and_after(min_phase):
        y = s.harmonics(torch.full((T,), f0), cep, N, min_phase=min_phase).numpy()
        click = np.arange(period - 1 + 2 * period, N - period, period)  # far from the edges
        before = sum(np.sum(y[c - 40 : c] ** 2) for c in click)
        after = sum(np.sum(y[c : c + 40] ** 2) for c in click)
        return before, after

    before, after = before_and_after(True)
    assert after > 10 * before
    before, after = before_and_after(False)
    assert 0.5 < after / before < 2


# --- noise in short pieces, and the synthesizer without the switch ------------------------


def test_noise_in_short_pieces_has_the_same_power():
    long = s.noise(flat_envelope(0.1), N, generator=torch.Generator().manual_seed(0))
    short = s.noise(flat_envelope(0.1), N, generator=torch.Generator().manual_seed(0), window=160, step=40)
    assert len(short) == N and torch.isfinite(short).all()
    ratio = (short.pow(2).mean() / long.pow(2).mean()).item()
    assert 0.8 < ratio < 1.25


def test_noise_in_short_pieces_follows_a_fast_change():
    """The loudness goes from almost zero to full in one frame: with short pieces the noise
    changes quickly, with the long 32 ms ones it "smears" before the change."""
    cep = flat_envelope(1e-3)
    cep[T // 2 :, 0] = np.log(0.3)
    before = slice((T // 2 - 3) * s.STEP, (T // 2 - 1) * s.STEP)  # 20 ms before the change
    smear = {}
    for name, options in (("long", {}), ("short", {"window": 160, "step": 40})):
        y = s.noise(cep, N, generator=torch.Generator().manual_seed(0), **options)
        smear[name] = y[before].pow(2).mean().item()
    assert smear["short"] < 0.3 * smear["long"]


def test_without_the_switch_voicing_does_not_matter():
    f0 = torch.full((T,), 130.0)
    a = s.synthesize(f0, torch.ones(T), flat_envelope(), flat_envelope(0.002), switch=False, free_noise=True)
    b = s.synthesize(f0, torch.zeros(T), flat_envelope(), flat_envelope(0.002), switch=False, free_noise=True)
    assert torch.allclose(a, b)
    comb = s.harmonics(f0, flat_envelope(), N)
    assert (a - comb).abs().max() > 0  # the noise is there too, always


def test_free_noise_with_the_switch_on_the_comb():
    """No comb in voiceless frames; the noise is everywhere, as much as its envelope says."""
    f0 = torch.full((T,), 130.0)
    voiceless = s.synthesize(f0, torch.zeros(T), flat_envelope(), flat_envelope(0.002), free_noise=True)
    noise_only = s.noise(flat_envelope(0.002), N, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(voiceless, noise_only, atol=1e-6)
    voiced = s.synthesize(f0, torch.ones(T), flat_envelope(), flat_envelope(0.002), free_noise=True)
    assert torch.allclose(voiced, s.harmonics(f0, flat_envelope(), N) + noise_only, atol=1e-5)


# --- the shape of the click -------------------------------------------------------------


def test_the_click_changes_the_shape_but_not_the_teeth_heights():
    f0 = torch.full((T,), 125.0)  # 128 samples per period: teeth exactly on the FFT bins
    cep = flat_envelope(0.05)
    click = torch.zeros(T, s.N_CLICK)
    click[:, 0], click[:, 3] = 0.4, -0.2
    without_it = s.harmonics(f0, cep, N)
    with_it = s.harmonics(f0, cep, N, click=click)
    assert (with_it - without_it).abs().max() > 0.1 * without_it.abs().max()  # the wave's shape changes
    piece = slice(20 * s.STEP, 20 * s.STEP + 2048)
    A = torch.fft.rfft(without_it[piece]).abs()
    B = torch.fft.rfft(with_it[piece]).abs()
    teeth = torch.arange(16, 1024, 16)  # 125 Hz with 2048 bins at 16 kHz: a tooth every 16 bins (below 8 kHz)
    assert torch.allclose(A[teeth], B[teeth], rtol=0.02)  # the teeth heights don't
    assert torch.allclose(s.harmonics(f0, cep, N, click=torch.zeros(T, s.N_CLICK)), without_it, atol=1e-5)


# --- batched: many sentences at once ------------------------------------------------------


def _different_sentences(b=3, t=40, seed=0):
    """b sentences of the same length but different in everything: pitch, voicing, envelopes, click."""
    g = torch.Generator().manual_seed(seed)
    f0 = 90 + 120 * torch.rand(b, t, generator=g)
    voiced = (torch.rand(b, t, generator=g) > 0.3).float()
    cep_a = torch.randn(b, t, s.N_CEP, generator=g) * 0.05
    cep_a[..., 0] = -3
    cep_r = torch.randn(b, t, s.N_CEP, generator=g) * 0.05
    cep_r[..., 0] = -5
    click = torch.randn(b, t, s.N_CLICK, generator=g) * 0.3
    return f0, voiced, cep_a, cep_r, click


def test_the_batched_comb_is_the_same_as_one_sentence_at_a_time():
    f0, _, cep_a, _, click = _different_sentences()
    n = (f0.shape[1] - 1) * s.STEP
    together = s.harmonics_batch(f0, cep_a, n, click=click)
    for i in range(f0.shape[0]):
        assert torch.allclose(together[i], s.harmonics(f0[i], cep_a[i], n, click=click[i]), atol=1e-4)


@pytest.mark.parametrize("free_noise", [True, False])
def test_one_sentence_batched_sounds_as_alone(free_noise):
    """With a single sentence and the same seed even the noise is identical."""
    f0, voiced, cep_a, cep_r, click = _different_sentences(b=1)
    together = s.synthesize_batch(f0, voiced, cep_a, cep_r, seed=7, free_noise=free_noise, click=click)
    alone = s.synthesize(f0[0], voiced[0], cep_a[0], cep_r[0], seed=7, free_noise=free_noise, click=click[0])
    assert torch.allclose(together[0], alone, atol=1e-5)


def test_many_sentences_batched_sound_as_one_at_a_time():
    """The noise is random (different seeds), so we turn it off: the rest must match."""
    f0, voiced, cep_a, cep_r, click = _different_sentences(b=4, seed=1)
    cep_r[..., 0] = -40  # noise at zero loudness
    together = s.synthesize_batch(f0, voiced, cep_a, cep_r, free_noise=True, click=click)
    for i in range(f0.shape[0]):
        alone = s.synthesize(f0[i], voiced[i], cep_a[i], cep_r[i], free_noise=True, click=click[i])
        assert torch.allclose(together[i], alone, atol=1e-4)


def test_the_batched_distance_is_the_same_as_one_pair_at_a_time():
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(3, 8000, generator=g), torch.randn(3, 8000, generator=g)
    a[1] = b[1]  # an identical pair: zero distance
    together = s.spectral_distance_batch(a, b)
    one_at_a_time = torch.stack([s.spectral_distance(x, y) for x, y in zip(a, b)])
    assert torch.allclose(together, one_at_a_time, atol=1e-5)
    assert together[1] < 1e-6


# --- at 24 kHz: the same checks, frames always 10 ms ------------------------------------------

SR24 = 24000
N24 = (T - 1) * audio.step_of(SR24)


def test_at_24_khz_a_frame_stays_10_ms():
    assert audio.step_of(SR24) == 240 and audio.step_of(s.SR) == 160
    assert audio.scale(audio.N_FFT, SR24) == 1536 and s.noise_window(SR24) == 768
    assert s.resolutions(SR24) == ((384, 96), (768, 192), (1536, 384))


@pytest.mark.parametrize("f0", [140.0, 210.0, 280.0])
def test_at_24_khz_the_comb_has_the_right_pitch(f0):
    """With a real-voice envelope (more energy in the lows). A flat comb up to 12 kHz makes
    such sharp "clicks" that YIN makes octave errors above 300 Hz, even at 16 kHz: real voices
    don't (on voice 6: octave errors in 0.6% of frames, which clean_pitch fixes)."""
    cep = flat_envelope()
    cep[:, 1] = 0.6
    y = s.harmonics(torch.full((T,), f0), cep, N24, SR24).numpy()
    assert len(y) == N24
    measured, voiced = audio.pitch(y, SR24)
    assert len(measured) == T and voiced[5:-5].all()
    assert np.median(measured[5:-5]) == pytest.approx(f0, rel=0.01)


def test_at_24_khz_analysis_and_synthesis_find_a_known_sound_again():
    cep = flat_envelope(0.05)
    cep[:, 1] = 0.6
    cep_noise = cep.clone()
    cep_noise[:, 0] -= 3
    original = s.synthesize(torch.full((T,), 210.0), torch.ones(T), cep, cep_noise, sr=SR24)
    assert len(original) == N24
    p = s.analyze(original.numpy(), SR24)
    assert p.sr == SR24 and len(p.f0) == T
    assert np.median(p.f0[p.voiced]) == pytest.approx(210, rel=0.01)
    rebuilt = p.render()
    noise = torch.randn(N24) * 0.05
    assert s.spectral_distance(rebuilt, original, SR24) < 0.5 * s.spectral_distance(noise, original, SR24)


def test_at_24_khz_the_batch_sounds_like_one_sentence_at_a_time():
    f0, voiced, cep_a, cep_r, click = _different_sentences(b=3, seed=2)
    cep_r[..., 0] = -40  # noise off: it is random
    together = s.synthesize_batch(f0, voiced, cep_a, cep_r, free_noise=True, click=click, sr=SR24)
    for i in range(3):
        alone = s.synthesize(f0[i], voiced[i], cep_a[i], cep_r[i], free_noise=True, click=click[i], sr=SR24)
        assert torch.allclose(together[i], alone, atol=1e-4)


def test_a_sounds_distance_from_itself_is_zero_at_24_khz():
    a = torch.randn(2, 12000)
    assert s.spectral_distance_batch(a, a.clone(), SR24).max() < 1e-6


def test_resampling_does_not_spoil_a_pure_tone():
    t = np.arange(24000) / SR24
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = audio.resample(x, SR24, 16000)
    assert len(y) == 16000
    expected = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    assert np.abs(y - expected)[100:-100].max() < 1e-3
    assert audio.resample(x, SR24, SR24) is x
