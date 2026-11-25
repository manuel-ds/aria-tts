"""Looking inside a sound: waveform, spectrogram, pitch, energy and spectral envelope.

The same tools prepare the dataset and check the synthesizer (the analysis-synthesis test).

Try:  uv run python -m aria.audio some/clips/*.wav
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

SR = 16000  # the project's "historical" sample rate (M-AILABS)
STEP = 160  # samples from one frame to the next: 10 ms at 16 kHz
N_FFT = 1024  # spectrogram window length: 64 ms at 16 kHz

# A frame ALWAYS lasts 10 ms, whatever the sample rate: 160 samples at 16 kHz, 240 at 24 kHz.
# So durations, pitch and the model think in frames and do not change; only the number of
# samples inside a frame does. Windows designed at 16 kHz are "scaled" to last the same
# number of milliseconds.


def step_of(sr: int) -> int:
    """How many samples in a 10 ms frame: 160 at 16 kHz, 240 at 24 kHz."""
    return sr // 100


def scale(samples_at_16k: int, sr: int) -> int:
    """A length designed at 16 kHz, brought to `sr` with the same duration in milliseconds."""
    return round(samples_at_16k * sr / SR)


def resample(x: np.ndarray, sr: int, new: int) -> np.ndarray:
    """Changes the sample rate (e.g. from 24 kHz to 16 kHz for speech recognizers).

    Done in the spectrum: Fourier transform, keep the frequencies up to half the lower sample
    rate (the Nyquist limit) and go back with the new length. No aliasing, because the
    frequencies that don't fit are removed."""
    if sr == new:
        return x
    n = round(len(x) * new / sr)
    X = np.fft.rfft(x)
    bins = n // 2 + 1
    Y = np.zeros(bins, dtype=complex)
    k = min(bins, len(X))
    Y[:k] = X[:k]
    return (np.fft.irfft(Y, n) * n / len(x)).astype(np.float32)


# ---------------------------------------------------------------------------------------
# Reading and writing
# ---------------------------------------------------------------------------------------


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Reads a 16-bit WAV: returns (samples between -1 and 1, samples per second)."""
    with wave.open(str(path), "rb") as f:
        if f.getsampwidth() != 2:
            raise ValueError(f"{path}: 16-bit WAV files are required")
        sr = f.getframerate()
        data = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
        if f.getnchannels() > 1:
            data = data.reshape(-1, f.getnchannels()).mean(axis=1)
    return data / 32768.0, sr


def write_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    data = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(data.tobytes())


# ---------------------------------------------------------------------------------------
# Frames and spectrum
# ---------------------------------------------------------------------------------------


def windows(x: np.ndarray, length: int, step: int = STEP) -> np.ndarray:
    """Cuts the signal into pieces `length` long, one every `step` samples.

    Frame k is centered on sample k·step, so a signal of L samples always gives
    1 + L // step frames, whatever the window length. This way pitch, energy and
    spectrogram have the same number of frames and can be compared.
    """
    x = np.pad(x, (length // 2, length - length // 2))
    n = 1 + (len(x) - length) // step
    indices = np.arange(length)[None, :] + step * np.arange(n)[:, None]
    return x[indices]


def stft(x: np.ndarray, n_fft: int | None = None, step: int | None = None, sr: int = SR) -> np.ndarray:
    """The spectrum of each frame. Rows = frames (time), columns = frequencies from 0 to sr/2.
    Without n_fft and step: 64 ms and 10 ms at sample rate `sr`."""
    n_fft, step = n_fft or scale(N_FFT, sr), step or step_of(sr)
    pieces = windows(x, n_fft, step) * np.hanning(n_fft)
    return np.fft.rfft(pieces, axis=1)


def frequencies(sr: int, n_fft: int | None = None) -> np.ndarray:
    """The frequency (in Hz) of each column of the spectrum."""
    return np.fft.rfftfreq(n_fft or scale(N_FFT, sr), 1 / sr)


def to_db(values: np.ndarray) -> np.ndarray:
    """From amplitude to decibels: the scale on which the ear perceives loudness."""
    return 20 * np.log10(np.abs(values) + 1e-10)


def spectrogram(x: np.ndarray, n_fft: int | None = None, step: int | None = None, sr: int = SR) -> np.ndarray:
    return to_db(stft(x, n_fft, step, sr))


def envelope(spectrum: np.ndarray, n_coeff: int = 30) -> np.ndarray:
    """The spectral envelope of a frame: the smooth curve under the teeth of the comb.

    Take the log of the spectrum and split it into "ripples" (the cepstrum). Fast ripples
    are the teeth of the comb, slow ones are the shape of the mouth: keep only the n_coeff
    slowest and rebuild the curve. These are the filter's numbers.
    """
    cepstrum = np.fft.irfft(np.log(np.abs(spectrum) + 1e-10))
    cepstrum[n_coeff : len(cepstrum) - n_coeff + 1] = 0
    return np.exp(np.fft.rfft(cepstrum).real)


# ---------------------------------------------------------------------------------------
# Energy and pitch
# ---------------------------------------------------------------------------------------


def energy_db(x: np.ndarray, length: int | None = None, step: int | None = None, sr: int = SR) -> np.ndarray:
    """How loud the sound is in each frame (RMS, in decibels). 25 ms window."""
    length, step = length or scale(400, sr), step or step_of(sr)
    rms = np.sqrt(np.mean(windows(x, length, step) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-10)


def pitch(
    x: np.ndarray,
    sr: int,
    step: int | None = None,
    fmin: float = 60.0,
    fmax: float = 400.0,
    threshold: float = 0.15,
    silence_db: float = 40.0,
    voice_threshold: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """The pitch of each frame, with the YIN algorithm. Returns (f0 in Hz, voiced yes/no).

    The idea: a voiced sound repeats itself every period. For each possible lag we compare
    the frame with a shifted copy of itself. The first lag at which the copy "matches" well
    (below `threshold`) is the period, and the pitch is 1 / period. If no lag matches that
    well, we take the best match.

    Voiced or voiceless is decided separately, with two checks:
      - the copy matches at least a little (trough below `voice_threshold`): in vowels the
        trough is almost always below 0.15, in s and f above 0.6;
      - the frame is not silence: within `silence_db` decibels of the loudest.
    Finally a single voiceless frame between two voiced ones becomes voiced.
    Measured on aligned phonemes: voiced vowels go from 73% to 90%, s/f/sc stay voiceless
    93% of the time (with `threshold` alone many vowels turned into whispers).
    """
    if sr > SR:
        # Above 16 kHz we measure at 16 kHz: frequencies over 8,000 Hz don't help find the
        # note, and they make the glottal "clicks" so narrow that the sample-by-sample
        # comparison gets confused (octave errors). Same 10 ms frames, so the same number of values.
        n_frames = 1 + len(x) // (step or step_of(sr))
        step_16k = round((step or step_of(sr)) * SR / sr)
        f0, voiced = pitch(resample(x, sr, SR), SR, step_16k, fmin, fmax, threshold, silence_db, voice_threshold)
        missing_frames = n_frames - len(f0)
        if missing_frames > 0:
            f0, voiced = np.pad(f0, (0, missing_frames), mode="edge"), np.pad(voiced, (0, missing_frames), mode="edge")
        return f0[:n_frames], voiced[:n_frames]
    step = step or step_of(sr)
    tau_min, tau_max = int(sr / fmax), int(sr / fmin)
    w = tau_max  # how much we compare: at least one period of the lowest voice
    pieces = windows(x, w + tau_max, step)
    base = pieces[:, :w]

    # d(τ): how different the frame is from its copy shifted by τ samples
    d = np.zeros((len(pieces), tau_max + 1))
    for tau in range(1, tau_max + 1):
        d[:, tau] = np.sum((base - pieces[:, tau : tau + w]) ** 2, axis=1)
    # normalized: d(τ) divided by the mean of d up to τ. About 1 when nothing repeats.
    dn = np.ones_like(d)
    mean = np.cumsum(d[:, 1:], axis=1) / np.arange(1, tau_max + 1)
    dn[:, 1:] = d[:, 1:] / np.maximum(mean, 1e-12)

    f0 = np.zeros(len(pieces))
    trough = np.ones(len(pieces))  # how well the copy matches at the chosen period (0 = perfectly)
    for k in range(len(pieces)):
        sub = np.nonzero(dn[k, tau_min:] < threshold)[0]
        tau = tau_min + (sub[0] if len(sub) else int(np.argmin(dn[k, tau_min:])))
        while tau < tau_max and dn[k, tau + 1] < dn[k, tau]:  # walk down to the bottom of the trough
            tau += 1
        a, b, c = dn[k, tau - 1], dn[k, tau], dn[k, min(tau + 1, tau_max)]
        curve = a - 2 * b + c
        f0[k] = sr / (tau + (0.5 * (a - c) / curve if curve > 0 else 0.0))  # a more precise bottom
        trough[k] = b

    en = energy_db(x, step=step, sr=sr)[: len(f0)]
    voiced = (trough < voice_threshold) & (en > en.max() - silence_db)
    isolated = ~voiced[1:-1] & voiced[:-2] & voiced[2:]
    voiced[1:-1] |= isolated
    f0[~voiced] = 0.0
    return f0, voiced


# ---------------------------------------------------------------------------------------
# A voice's profile
# ---------------------------------------------------------------------------------------


def voice_profile(x: np.ndarray, sr: int, text: str | None = None) -> dict:
    """A few measurements that describe how someone speaks in a clip."""
    f0, voiced = pitch(x, sr)
    en = energy_db(x, sr=sr)
    speech = en > en.max() - 35
    voices = f0[voiced]
    profile = {
        "duration_s": len(x) / sr,
        "pause_pct": 100 * (1 - speech.mean()),
        "pitch_median_hz": float(np.median(voices)) if len(voices) else 0.0,
        "pitch_low_hz": float(np.percentile(voices, 5)) if len(voices) else 0.0,
        "pitch_high_hz": float(np.percentile(voices, 95)) if len(voices) else 0.0,
    }
    profile["range_semitones"] = (
        12 * np.log2(profile["pitch_high_hz"] / profile["pitch_low_hz"]) if len(voices) else 0.0
    )
    if text:
        from aria.stress import nuclei
        from aria.phonemes import stress_piece, split_sentence
        from aria.normalize import normalize_text

        words = [p for p in split_sentence(normalize_text(text)) if p[0].isalpha()]
        syllables = sum(len(nuclei(stress_piece(p))) for p in words)
        profile["syllables_per_second"] = syllables / (speech.sum() * step_of(sr) / sr)
    return profile


def _find_text(path: Path) -> str | None:
    """Looks for a clip's transcription in a metadata.csv or choices.txt in the same folder."""
    for name in ("choices.txt", "metadata.csv"):
        manifest = path.parent / name
        if manifest.exists():
            for row in manifest.read_text(encoding="utf-8").splitlines():
                fields = row.split("|")
                if fields[0] == path.stem and len(fields) > 1:
                    return fields[1]
    text = path.with_suffix(".txt")
    return text.read_text(encoding="utf-8").strip() if text.exists() else None


def main(argv: list[str] | None = None) -> None:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print("usage: python -m aria.audio file.wav [more.wav ...]")
        return
    print(f"{'clip':<42} {'length':>7} {'pauses':>6} {'pitch':>6} {'low–high Hz':>11} {'semit.':>6} {'syl/s':>6}")
    for path in paths:
        x, sr = read_wav(path)
        c = voice_profile(x, sr, _find_text(path))
        syl = f"{c['syllables_per_second']:.1f}" if "syllables_per_second" in c else "–"
        print(
            f"{path.stem[:42]:<42} {c['duration_s']:>6.1f}s {c['pause_pct']:>5.0f}% "
            f"{c['pitch_median_hz']:>5.0f} {c['pitch_low_hz']:>5.0f}–{c['pitch_high_hz']:<5.0f} "
            f"{c['range_semitones']:>6.1f} {syl:>6}"
        )


if __name__ == "__main__":
    main()
