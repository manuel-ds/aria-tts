"""The source-filter synthesizer: from pitch and spectral envelopes to the sound wave.

The synthesizer learns nothing: it is a formula. For each frame (10 ms) it gets:
  - f0             the pitch, that is the spacing between the teeth of the harmonic comb
  - voiced         whether the frame has the comb (vocal folds) or only noise
  - cep_harmonic   the comb's envelope, in N_CEP numbers (cepstral coefficients)
  - cep_noise      the noise's envelope, in another N_CEP numbers
and returns the samples of the wave.

It is written in PyTorch rather than numpy because PyTorch can run the "backward pass": the
same formula can be attached to the neural network and trained together with it (DDSP).

It also contains the reverse path, `analyze()`: from a real clip it measures f0, voicing and the
two envelopes. Analyzing and then resynthesizing is the "analysis-synthesis test".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from aria import audio

SR = 16000
STEP = audio.STEP  # 160 samples = 10 ms
N_CEP = 60  # how many numbers describe an envelope (it used to be 30: with 60 the formants are sharper)
N_CLICK = 16  # how many numbers describe the shape of the vocal-fold click (see `click_phase`)
N_FFT_NOISE = 512  # window of the noise filter: 32 ms (at 16 kHz)
# All the lengths above are designed at 16 kHz. At another sample rate (e.g. 24 kHz) a frame
# stays 10 ms and windows last the same milliseconds: see audio.step_of and audio.scale.
# Functions that work in samples take `sr` and adapt by themselves.


def noise_window(sr: int) -> int:
    """The noise filter's window at this sample rate: always 32 ms."""
    return audio.scale(N_FFT_NOISE, sr)


# ---------------------------------------------------------------------------------------
# From the envelope's numbers to the envelope's height
# ---------------------------------------------------------------------------------------


def curve(cep: torch.Tensor, freq: torch.Tensor, sr: int = SR) -> torch.Tensor:
    """The envelope's (log) height at frequencies `freq`, frame by frame.

        log H(f) = c0 + 2 · Σ_q c_q · cos(2π · f · q / sr)

    Each coefficient c_q is a "ripple" of the envelope: c0 is the overall loudness, the first
    ones describe the wide humps, the last ones the details. cep: [T, Q] · freq: [T, K] or [K] → [T, K]
    """
    return _sum_of_waves(cep, freq, sr, torch.cos, c0_weight=1.0, weight=2.0)


def phase_shift(cep: torch.Tensor, freq: torch.Tensor, sr: int = SR) -> torch.Tensor:
    """How much the envelope "delays" each tooth, if the mouth behaves like a real filter.

        φ(f) = −2 · Σ_q c_q · sin(2π · f · q / sr)        (c0 adds no shift)

    The twin of `curve`: same numbers, sine instead of cosine. Such a filter is called
    "minimum phase": it answers each vocal-fold click right after the click, like a drum that
    rings, and never before. Without the shift all teeth restart aligned at every period and
    the click stays as dry as a whip: the "buzzy" sound.
    cep: [T, Q] · freq: [T, K] or [K] → [T, K], in radians.
    """
    return _sum_of_waves(cep, freq, sr, torch.sin, c0_weight=0.0, weight=-2.0)


def click_phase(click: torch.Tensor, freq: torch.Tensor, sr: int = SR) -> torch.Tensor:
    """The extra shift that gives the vocal-fold click its shape.

        ψ(f) = 2 · Σ_{q=1..Q} b_q · sin(2π · f · q / sr)

    Minimum phase (`phase_shift`) describes the mouth ringing AFTER the click. But the glottis
    does not snap shut at once: it opens slowly and closes quickly, and that happens BEFORE the
    click. It is the "anticausal" part of the filter, with the opposite sign. Here it is left
    free: Q numbers per frame that move the teeth relative to each other without changing
    their height. The spectral distance hardly sees it: the GAN's critics teach it.
    click: [T, Q] · freq: [T, K] or [K] → [T, K], in radians.
    """
    with_zero = torch.cat([torch.zeros_like(click[..., :1]), click], dim=-1)  # q starts at 1
    return _sum_of_waves(with_zero, freq, sr, torch.sin, c0_weight=0.0, weight=2.0)


def _sum_of_waves(cep, freq, sr, wave, c0_weight: float, weight: float) -> torch.Tensor:
    q = torch.arange(cep.shape[-1], dtype=cep.dtype, device=cep.device)
    weights = torch.full_like(q, weight)
    weights[0] = c0_weight
    if freq.dim() == 1:  # the same frequencies for every frame: one matrix product is enough
        return cep @ (weights * wave(2 * torch.pi * freq[:, None] * q / sr)).T
    return torch.einsum("...kq,...q->...k", wave(2 * torch.pi * freq[..., None] * q / sr), cep * weights)


def to_samples(values: torch.Tensor, n: int, step: int = STEP) -> torch.Tensor:
    """From one value every 10 ms to one value per sample, interpolating in a straight line.

    Frame k sits at sample k · step (as in aria.audio). values: [T] or [T, K] → [n] or [n, K]

    The same result as `at_positions` on the grid 0, 1/step, 2/step…, without its gathers:
    every frame is blended with the next one through `step` fixed weights, so the whole thing
    is one broadcast. With the shifts below stretched once, Aria speaks about 1.8× faster on one
    server CPU thread (RTFx 11 → 20), with the same samples.
    """
    v = values if values.dim() == 2 else values[:, None]
    t = v.shape[0]
    following = torch.cat([v[1:], v[-1:]])  # after the last frame, the last value stays
    w = (torch.arange(step, dtype=torch.float64, device=v.device) / step).to(v.dtype)[None, :, None]
    out = (v[:, None, :] * (1 - w) + following[:, None, :] * w).reshape(t * step, v.shape[1])
    if n > t * step:
        out = torch.cat([out, v[-1:].expand(n - t * step, -1)])
    out = out[:n]
    return out if values.dim() == 2 else out[:, 0]


def at_positions(values: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """The frame values read at arbitrary positions (in frames, fractional too), in a straight line."""
    t = values.shape[0]
    i0 = position.floor().long().clamp(max=t - 1)
    i1 = (i0 + 1).clamp(max=t - 1)
    w = (position - position.floor()).to(values.dtype)
    if values.dim() == 2:
        w = w[:, None]
    return values[i0] * (1 - w) + values[i1] * w


# ---------------------------------------------------------------------------------------
# The two sources, already filtered
# ---------------------------------------------------------------------------------------


def comb_phase(f0: torch.Tensor, n: int, sr: int = SR) -> torch.Tensor:
    """Where we are in the vibration, sample by sample: back to zero at every "click"."""
    f0_samples = to_samples(torch.as_tensor(f0).double(), n, audio.step_of(sr))
    return torch.remainder(2 * torch.pi * torch.cumsum(f0_samples / sr, dim=0), 2 * torch.pi).float()


def harmonics(
    f0: torch.Tensor,
    cep: torch.Tensor,
    n: int,
    sr: int = SR,
    min_phase: bool = True,
    click: torch.Tensor | None = None,
) -> torch.Tensor:
    """The comb filtered by the envelope: Σ_k A_k(t) · cos(k · phase(t) + φ_k(t)).

    Tooth k sits at frequency k · f0, and its height A_k is the envelope's height at that point:
    literally the "comb cut by the envelope". φ_k is the envelope's phase shift at that point
    (see `phase_shift`); with min_phase=False it is zero, as in the first synthesizer.
    With `click` ([T, N_CLICK]) the teeth also get the shift of `click_phase`.
    f0 must be > 0 in voiceless frames too (an interpolated value is enough there).
    """
    f0 = torch.as_tensor(f0, dtype=torch.float32)
    step = audio.step_of(sr)
    phase = comb_phase(f0, n, sr)
    k = torch.arange(1, int(sr / 2 / max(float(f0.min()), 50.0)) + 1, dtype=torch.float32, device=f0.device)
    frequencies = f0[:, None] * k  # [T, K]: where each tooth is, in each frame
    amplitudes = torch.exp(curve(cep, frequencies, sr)) * (frequencies < sr / 2)  # no teeth above sr/2
    angle = phase[:, None] * k
    # the two shifts are added frame by frame and stretched to samples once: the stretching is
    # a straight line, so the sum doesn't change (up to rounding), and it costs half
    shift = phase_shift(cep, frequencies, sr) if min_phase else None
    if click is not None:
        shift = click_phase(click, frequencies, sr) if shift is None else shift + click_phase(click, frequencies, sr)
    if shift is not None:
        angle = angle + to_samples(shift, n, step)
    return (to_samples(amplitudes, n, step) * torch.cos(angle)).sum(-1)


def noise_frequencies(device=None, sr: int = SR, window: int | None = None) -> torch.Tensor:
    """The frequencies at which the noise filter sets the height."""
    window = window or noise_window(sr)
    return torch.arange(window // 2 + 1, dtype=torch.float32, device=device) * sr / window


def noise(
    cep: torch.Tensor,
    n: int,
    sr: int = SR,
    generator: torch.Generator | None = None,
    gain: torch.Tensor | None = None,
    window: int | None = None,
    step: int | None = None,
) -> torch.Tensor:
    """The filtered noise: white noise ("sand" of all frequencies) with the given envelope.

    The filter works on pieces `window` samples long, one every `step`. Long pieces describe
    frequencies well but "smear" fast changes (the burst of a t); with a `step` smaller than a
    frame, the filter goes in a straight line between frames.
    `gain` ([T, F] over `noise_frequencies`) multiplies the filter, frame by frame.
    Without `window` and `step`: 32 ms and 10 ms at sample rate `sr`."""
    frame = audio.step_of(sr)
    window, step = window or noise_window(sr), step or frame
    white = torch.randn(n, generator=generator, device=cep.device)
    w = torch.hann_window(window, device=cep.device)
    X = torch.stft(white, window, step, window=w, center=True, return_complex=True)
    filt = torch.exp(curve(cep, noise_frequencies(cep.device, sr, window), sr))  # [T, F]
    if gain is not None:
        filt = filt * gain
    if step != frame:
        positions = torch.arange(X.shape[1], dtype=torch.float64, device=cep.device) * step / frame
        filt = at_positions(filt, positions)
    t = min(filt.shape[0], X.shape[1])
    return torch.istft(X[:, :t] * filt[:t].T, window, step, window=w, length=n)


def jitter(n_frames: int, semitones: float, seed: int = 0) -> torch.Tensor:
    """Small pitch irregularities, as in a real voice: a factor to multiply the pitch by,
    frame by frame. Two thirds of the variation are slow (a drift over about 170 ms), one third
    fast (frame to frame). `semitones` is the typical size: 0 = none."""
    if semitones <= 0:
        return torch.ones(n_frames)
    g = torch.Generator().manual_seed(seed + 7919)
    fast = torch.randn(n_frames, generator=g)
    slow = torch.nn.functional.avg_pool1d(torch.randn(1, 1, n_frames + 16, generator=g), 17, stride=1)[0, 0]
    slow = slow / slow.std().clamp(min=1e-6)
    return 2 ** ((2 * slow + fast) / math.sqrt(5) * semitones / 12)


def synthesize(
    f0,
    voiced,
    cep_harmonic,
    cep_noise,
    n_samples: int | None = None,
    aspiration: float = 0.05,
    seed: int = 0,
    min_phase: bool = True,
    switch: bool = True,
    free_noise: bool = False,
    noise_window: int | None = None,
    noise_step: int | None = None,
    click=None,
    sr: int = SR,
) -> torch.Tensor:
    """Comb + noise. Voiceless frames have only noise. Voiced frames have the comb and a
    trickle of noise (`aspiration`, the breath that always comes with the voice).

    With free_noise=True the noise has no rules: it is in every frame and how much of it there
    is, band by band, is decided only by its envelope (`aspiration` doesn't matter).
    With switch=False the comb stays on in voiceless frames too (as in tiny-voca): but on
    recordings with room echo the comb imitates the vowel tails inside the consonants, and it
    sounds like a fake echo.
    `noise_window` and `noise_step`: the pieces of the noise filter (see `noise`).
    `click` ([T, N_CLICK]): the shape of the vocal-fold click (see `click_phase`).
    min_phase=False rebuilds the first version's comb, with all the teeth aligned.
    `sr`: the sample rate (16 kHz for the M-AILABS voice, 24 kHz for the synthetic voice)."""
    cep_harmonic = torch.as_tensor(cep_harmonic, dtype=torch.float32)
    device = cep_harmonic.device  # work where the envelopes are: CPU or GPU
    cep_noise = torch.as_tensor(cep_noise, dtype=torch.float32, device=device)
    f0 = torch.as_tensor(f0, dtype=torch.float32, device=device)
    s = torch.as_tensor(voiced, dtype=torch.float32, device=device)
    step = audio.step_of(sr)
    n = n_samples or (len(f0) - 1) * step
    generator = torch.Generator(device=device).manual_seed(seed)
    pieces = {"window": noise_window, "step": noise_step, "sr": sr}
    if click is not None:
        click = torch.as_tensor(click, dtype=torch.float32, device=device)
    comb = harmonics(f0, cep_harmonic, n, sr, min_phase=min_phase, click=click)
    if switch:
        comb = to_samples(s, n, step) * comb
    if free_noise:
        return comb + noise(cep_noise, n, generator=generator, **pieces)
    return comb + to_samples(1 - s * (1 - aspiration), n, step) * noise(cep_noise, n, generator=generator, **pieces)


# ---------------------------------------------------------------------------------------
# Batched: many sentences at once, for training on the GPU
# ---------------------------------------------------------------------------------------
# The same formulas as above, with one more dimension in front (the sentences of the batch).
# On the GPU what matters most is HOW MANY operations are launched: playing 16 sentences one at
# a time launches 16 times as many. Here all sentences have the same length.


def to_samples_batch(values: torch.Tensor, n: int, step: int = STEP) -> torch.Tensor:
    """Like `to_samples`, for many sentences: [B, T] or [B, T, K] → [B, n] or [B, n, K]."""
    t = values.shape[1]
    position = torch.arange(n, dtype=torch.float64, device=values.device) / step
    i0 = position.floor().long().clamp(max=t - 1)
    i1 = (i0 + 1).clamp(max=t - 1)
    w = (position - position.floor()).to(values.dtype).view(1, n, *([1] * (values.dim() - 2)))
    return values[:, i0] * (1 - w) + values[:, i1] * w


def harmonics_batch(f0, cep, n: int, sr: int = SR, min_phase: bool = True, click=None) -> torch.Tensor:
    """Like `harmonics`, for many sentences: f0 [B, T], cep [B, T, Q] → [B, n]."""
    step = audio.step_of(sr)
    f0_samples = to_samples_batch(f0.double(), n, step)
    phase = torch.remainder(2 * torch.pi * torch.cumsum(f0_samples / sr, dim=1), 2 * torch.pi).float()
    k = torch.arange(1, int(sr / 2 / max(float(f0.min()), 50.0)) + 1, dtype=torch.float32, device=f0.device)
    frequencies = f0[..., None] * k  # [B, T, K]
    amplitudes = torch.exp(curve(cep, frequencies, sr)) * (frequencies < sr / 2)
    angle = phase[..., None] * k  # [B, n, K]
    shift = phase_shift(cep, frequencies, sr) if min_phase else None  # as in `harmonics`: one stretch
    if click is not None:
        shift = click_phase(click, frequencies, sr) if shift is None else shift + click_phase(click, frequencies, sr)
    if shift is not None:
        angle = angle + to_samples_batch(shift, n, step)
    return (to_samples_batch(amplitudes, n, step) * torch.cos(angle)).sum(-1)


def noise_batch(cep, n: int, sr: int = SR, generator: torch.Generator | None = None) -> torch.Tensor:
    """Like `noise`, for many sentences: cep [B, T, Q] → [B, n]."""
    window, step = noise_window(sr), audio.step_of(sr)
    white = torch.randn(cep.shape[0], n, generator=generator, device=cep.device)
    w = torch.hann_window(window, device=cep.device)
    X = torch.stft(white, window, step, window=w, center=True, return_complex=True)  # [B, F, T]
    filt = torch.exp(curve(cep, noise_frequencies(cep.device, sr), sr))  # [B, T, F]
    t = min(filt.shape[1], X.shape[2])
    return torch.istft(X[..., :t] * filt[:, :t].transpose(1, 2), window, step, window=w, length=n)


def synthesize_batch(
    f0, voiced, cep_harmonic, cep_noise, aspiration: float = 0.05, seed: int = 0,
    min_phase: bool = True, free_noise: bool = False, click=None, sr: int = SR,
) -> torch.Tensor:  # fmt: skip
    """Like `synthesize` (with the switch on the comb), for many sentences of the same length:
    f0 and voiced [B, T], envelopes [B, T, Q] → waves [B, (T − 1) · STEP]."""
    step = audio.step_of(sr)
    n = (f0.shape[1] - 1) * step
    generator = torch.Generator(device=cep_harmonic.device).manual_seed(seed)
    s = voiced.float()
    comb = to_samples_batch(s, n, step) * harmonics_batch(f0, cep_harmonic, n, sr, min_phase=min_phase, click=click)
    noise_part = noise_batch(cep_noise, n, sr, generator=generator)
    if free_noise:
        return comb + noise_part
    return comb + to_samples_batch(1 - s * (1 - aspiration), n, step) * noise_part


# ---------------------------------------------------------------------------------------
# The reverse path: from audio to parameters
# ---------------------------------------------------------------------------------------


@dataclass
class Params:
    f0: np.ndarray  # [T] Hz, > 0 everywhere (interpolated in voiceless frames)
    voiced: np.ndarray  # [T] bool
    cep_harmonic: np.ndarray  # [T, N_CEP]
    cep_noise: np.ndarray  # [T, N_CEP]
    n_samples: int
    sr: int = SR  # the sample rate of the analyzed clip

    def render(self, **options) -> torch.Tensor:
        options.setdefault("sr", self.sr)
        return synthesize(
            self.f0, self.voiced, self.cep_harmonic, self.cep_noise, self.n_samples, **options
        )


def clean_pitch(f0: np.ndarray, voiced: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cleans up the measured pitch and fills it in where it is missing.

    1. Voiced stretches shorter than 3 frames (30 ms) are almost always errors: they become voiceless.
    2. Octave jumps (the value doubles or halves for a moment) are replaced with the median of
       the nearby frames.
    3. Voiceless frames get an interpolated pitch: the synthesizer needs it to keep the comb
       "turning" even when it is off.
    """
    voiced = voiced.copy()
    start = None
    for k in range(len(voiced) + 1):
        on = k < len(voiced) and voiced[k]
        if on and start is None:
            start = k
        elif not on and start is not None:
            if k - start < 3:
                voiced[start:k] = False
            start = None

    f0 = f0.copy()
    indices = np.nonzero(voiced)[0]
    if len(indices) == 0:
        return np.full_like(f0, 120.0), voiced
    values = f0[indices]
    median = np.array([np.median(values[max(i - 4, 0) : i + 5]) for i in range(len(values))])
    jump = (values > 1.6 * median) | (values < median / 1.6)
    values[jump] = median[jump]
    f0[indices] = values
    return np.interp(np.arange(len(f0)), indices, values), voiced


def analyze(
    x: np.ndarray, sr: int = SR, n_cep: int = N_CEP, pitch: tuple[np.ndarray, np.ndarray] | None = None
) -> Params:
    """Measures on a real clip all the numbers the synthesizer needs.
    `pitch` = (f0, voiced) already measured by another tool, instead of our YIN."""
    f0, voiced = clean_pitch(*(pitch if pitch is not None else audio.pitch(x, sr)))
    n_fft = audio.scale(audio.N_FFT, sr)  # 64 ms, whatever the sample rate
    X = np.abs(audio.stft(x, n_fft, sr=sr))  # [T, F], Hann window of n_fft samples
    window = np.hanning(n_fft)

    # Noise envelope: the spectrum "smoothed" with the cepstrum, in density units, that is
    # divided by the window's energy: so it doesn't depend on how long the window is.
    log_density = np.log(X + 1e-8) - 0.5 * np.log(np.sum(window**2))
    cep_noise = np.fft.irfft(log_density, axis=1)[:, :n_cep]

    # Comb envelope: measure the height of each tooth and look for the n_cep numbers whose
    # curve passes as close as possible to the peaks (least squares).
    cep_harmonic = cep_noise.copy()
    q = np.arange(n_cep)
    resolution = sr / n_fft
    for t in np.nonzero(voiced)[0]:
        teeth = f0[t] * np.arange(1, int((sr / 2 - 200) / f0[t]) + 1)
        columns = np.round(teeth / resolution).astype(int)
        peaks = np.max([X[t, np.clip(columns + d, 0, X.shape[1] - 1)] for d in (-1, 0, 1)], axis=0)
        y = np.log(2 * peaks / window.sum() + 1e-8)  # amplitude of each tooth
        B = 2 * np.cos(2 * np.pi * teeth[:, None] * q / sr)
        B[:, 0] = 1
        smooth = 0.002 * len(teeth) * np.diag(q.astype(float) ** 2)  # prefer smooth envelopes
        cep_harmonic[t] = np.linalg.solve(B.T @ B + smooth, B.T @ y)

    return Params(f0, voiced, cep_harmonic, cep_noise, len(x), sr=sr)


# ---------------------------------------------------------------------------------------
# Comparing two sounds, and letting the gradient improve the numbers
# ---------------------------------------------------------------------------------------

RESOLUTIONS = ((256, 64), (512, 128), (1024, 256))  # at 16 kHz: 16, 32 and 64 ms windows


def resolutions(sr: int = SR) -> tuple[tuple[int, int], ...]:
    """The comparison's three resolutions, with the same durations in milliseconds at any sample rate."""
    return tuple((audio.scale(n, sr), audio.scale(p, sr)) for n, p in RESOLUTIONS)


def spectral_distance_batch(a: torch.Tensor, b: torch.Tensor, sr: int = SR) -> torch.Tensor:
    """Like `spectral_distance`, but for many pairs at once: a and b [B, N] → one distance per pair [B]."""
    total = 0.0
    for n_fft, step in resolutions(sr):
        window = torch.hann_window(n_fft, device=a.device)
        A = torch.stft(a, n_fft, step, window=window, return_complex=True).abs() + 1e-5
        B = torch.stft(b, n_fft, step, window=window, return_complex=True).abs() + 1e-5
        total = total + (A.log() - B.log()).abs().mean(dim=(1, 2)) + \
            torch.linalg.norm(A - B, dim=(1, 2)) / torch.linalg.norm(B, dim=(1, 2))  # fmt: skip
    return total / len(RESOLUTIONS)


def spectral_distance(a: torch.Tensor, b: torch.Tensor, sr: int = SR) -> torch.Tensor:
    """How different two sounds are, comparing their spectrograms at several resolutions.

    For each resolution: the difference between the logs (weighs loud and quiet parts the
    same) plus the relative difference of the amplitudes (weighs the loud parts more).
    """
    n = min(len(a), len(b))
    total = 0.0
    for n_fft, step in resolutions(sr):
        window = torch.hann_window(n_fft, device=a.device)
        A = torch.stft(a[:n], n_fft, step, window=window, return_complex=True).abs() + 1e-5
        B = torch.stft(b[:n], n_fft, step, window=window, return_complex=True).abs() + 1e-5
        total = total + (A.log() - B.log()).abs().mean() + torch.linalg.norm(A - B) / torch.linalg.norm(B)
    return total / len(RESOLUTIONS)


def optimize(
    params: Params, x: np.ndarray, steps: int = 150, lr: float = 0.02, every: int = 25, **options
) -> tuple[Params, list[float]]:
    """The "musician who learns by ear": corrects the envelopes by gradient descent.

    At each step: play, compare the spectrogram with the original, run the backward pass and
    move every number a little in the direction that reduces the difference.
    The pitch stays the measured one: only the two envelopes are learned.
    `options` go to the synthesizer (e.g. switch).
    """
    target = torch.as_tensor(x, dtype=torch.float32)
    cep_a = torch.tensor(params.cep_harmonic, dtype=torch.float32, requires_grad=True)
    cep_r = torch.tensor(params.cep_noise, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.Adam([cep_a, cep_r], lr=lr)
    history = []
    for step in range(steps):
        sound = synthesize(params.f0, params.voiced, cep_a, cep_r, params.n_samples, sr=params.sr, **options)
        loss = spectral_distance(sound, target, params.sr)
        optimizer.zero_grad()
        loss.backward()  # the backward pass, through the whole synthesizer
        optimizer.step()
        history.append(loss.item())
        if every and (step % every == 0 or step == steps - 1):
            print(f"step {step:>4}   distance {loss.item():.3f}")
    improved = Params(
        params.f0, params.voiced, cep_a.detach().numpy(), cep_r.detach().numpy(),
        params.n_samples, params.sr,
    )  # fmt: skip
    return improved, history
