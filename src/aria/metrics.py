"""Metrics and plots of a training run.

    uv run --group data python -m aria.metrics data/runs/first

Reads `history.json` (the losses, one average every 50 steps) and the audio samples saved
every 2,000 steps. Measures with wav2vec2 how intelligible the samples are (CER) and saves
the plots in <run>/plots/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# colors and inks from a reference chart palette
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # the palette's first three colors, in order
INK, INK_2, GRID, EDGE = "#0b0b0b", "#52514e", "#e8e7e3", "#c3c2b7"

LOSSES = {
    "durations": "Durations (rhythm)",
    "pitch": "Pitch (melody)",
    "voiced": "Voiced / voiceless",
    "energy": "Energy (loudness)",
    "sound": "Sound (spectral distance)",
    # version 2: only present if the model has them
    "pauses": "Pauses (yes or no?)",
    "melody": "Drawn melody (painter)",
    "teacher": "Teacher (BERT)",
}


def sample_cer(run: Path) -> dict[int, float]:
    """For each saved group of samples: wav2vec2's mean letter error.
    The result is remembered in <run>/cer.json, so it is not computed again."""
    memory = run / "cer.json"
    computed = {int(k): v for k, v in json.loads(memory.read_text()).items()} if memory.exists() else {}
    folders = sorted((run / "samples").glob("step_*"))
    missing_items = [c for c in folders if int(c.name.split("_")[1]) not in computed]
    if missing_items:
        import torch
        from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

        from aria import audio
        from aria.dataset import ALIGNER_MODEL, edit_distance, sequence

        asr = Wav2Vec2ForCTC.from_pretrained(ALIGNER_MODEL).eval()
        tok = Wav2Vec2CTCTokenizer.from_pretrained(ALIGNER_MODEL)
        for folder in missing_items:
            texts = dict(r.split(": ", 1) for r in (folder / "texts.txt").read_text(encoding="utf-8").splitlines())
            errors = []
            for wav in sorted(folder.glob("*.wav")):
                x, _ = audio.read_wav(wav)
                with torch.inference_mode():
                    ids = asr(torch.tensor((x - x.mean()) / np.sqrt(x.var() + 1e-7))[None]).logits[0].argmax(-1)
                real = sequence(texts[wav.stem])[1].replace("|", " ")
                errors.append(edit_distance(tok.decode(ids).replace("'", ""), real) / len(real))
            computed[int(folder.name.split("_")[1])] = float(np.mean(errors))
        memory.write_text(json.dumps(computed))
    return dict(sorted(computed.items()))


def _style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 110, "axes.edgecolor": EDGE, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
    })  # fmt: skip
    return plt


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    nucleus = np.ones(window) / window
    return np.convolve(np.pad(values, (window // 2, window - 1 - window // 2), mode="edge"), nucleus, "valid")


def plots(run: Path, max_lr: float = 3e-4) -> list[Path]:
    from aria.train import lr_schedule

    plt = _style()
    history = json.loads((run / "history.json").read_text())
    if not history:  # losses are logged every 50 steps: a shorter run has none
        print(f"{run}: no losses logged, no plots")
        return []
    steps = np.array([r["step"] for r in history])
    val_path = run / "validation.json"
    validation = json.loads(val_path.read_text()) if val_path.exists() else []
    val_steps = np.array([r["step"] for r in validation])
    folder = run / "plots"
    folder.mkdir(exist_ok=True)
    saved_ones = []

    # 1. the losses: one plot each (different scales: no dual axis)
    present_ones = {k: t for k, t in LOSSES.items() if k in history[-1]}
    plot_rows = -(-(len(present_ones) + 1) // 3)  # one extra cell for the GAN or the learning rate
    fig, axes = plt.subplots(plot_rows, 3, figsize=(12, 3.1 * plot_rows))
    for ax in axes.flat[len(present_ones) + 1 :]:
        ax.set_visible(False)
    for ax, (key, title) in zip(axes.flat, present_ones.items()):
        values = np.array([r[key] for r in history])
        ax.plot(steps / 1000, values, color=BLUE, lw=1, alpha=0.25)
        ax.plot(steps / 1000, moving_average(values, 20), color=BLUE, lw=2, label="training")
        if validation:
            ax.plot(val_steps / 1000, [r[key] for r in validation], color=ORANGE, lw=2, marker="o", ms=4,
                    label="validation (unseen sentences)")  # fmt: skip
            if key == "durations":
                ax.legend(frameon=False, loc="upper right")
        ax.set_title(title, loc="left")
        ax.annotate(f"{values[-20:].mean():.3f}", (steps[-1] / 1000, moving_average(values, 20)[-1]),
                    xytext=(-4, 8), textcoords="offset points", ha="right", color=INK, fontsize=9)  # fmt: skip
    ax = axes.flat[len(present_ones)]
    if "critics" in history[-1]:
        for key, color, name in (("critics", BLUE, "critics"), ("adversarial", ORANGE, "adversarial"),
                                     ("imitation", AQUA, "imitation")):  # fmt: skip
            ax.plot(steps / 1000, moving_average(np.array([r[key] for r in history]), 20), color=color, lw=2, label=name)
        ax.legend(frameon=False)
        ax.set_title("The GAN game", loc="left")
    else:
        ax.plot(steps / 1000, [max_lr * lr_schedule(p, int(steps[-1])) * 1e4 for p in steps], color=BLUE, lw=2)
        ax.set_title("Learning rate (×10⁻⁴)", loc="left")
    for ax in axes.flat:
        ax.set_xlabel("step (thousands)")
    fig.suptitle(f"{run.name}: losses during training (thick line: mean over 1,000 steps)",
                 x=0.01, ha="left", fontsize=12, color=INK)  # fmt: skip
    fig.tight_layout()
    saved_ones.append(folder / "losses.png")
    fig.savefig(saved_ones[-1], facecolor="white")
    plt.close(fig)

    if validation and "pitch_range" in validation[0]:
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(val_steps / 1000, [100 * r["pitch_range"] for r in validation], color=BLUE, lw=2, marker="o", ms=5,
                label="mean melody")  # fmt: skip
        if "painter_pitch_range" in validation[-1]:
            ax.plot(val_steps / 1000, [100 * r.get("painter_pitch_range", np.nan) for r in validation], color=AQUA,
                    lw=2, marker="o", ms=5, label="painter (temperature 1)")  # fmt: skip
            ax.legend(frameon=False, loc="lower right")
        ax.axhline(100, color=INK_2, lw=1, ls="--")
        ax.annotate("range of the real voice", (val_steps[0] / 1000, 100), xytext=(0, 4),
                    textcoords="offset points", color=INK_2)  # fmt: skip
        ax.set_ylim(0, 115)
        ax.set_xlabel("step (thousands)")
        ax.set_ylabel("% of the real range")
        ax.set_title("Monotony: how much the predicted melody moves (validation sentences)", loc="left")
        fig.tight_layout()
        saved_ones.append(folder / "melody.png")
        fig.savefig(saved_ones[-1], facecolor="white")
        plt.close(fig)

    # 2. intelligibility of the validation samples
    try:
        cer = sample_cer(run)
    except ImportError:
        cer = {}
    if cer:
        fig, ax = plt.subplots(figsize=(8, 3.4))
        x, y = np.array(list(cer)) / 1000, np.array(list(cer.values())) * 100
        ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=5)
        ax.set_ylim(0, max(6, y.max() * 1.2))
        ax.set_xlabel("step (thousands)")
        ax.set_ylabel("letter error (%)")
        ax.set_title("Intelligibility: wav2vec2's error on the validation sentences (mean of 3)", loc="left")
        ax.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), xytext=(0, 8), textcoords="offset points", ha="center")
        fig.tight_layout()
        saved_ones.append(folder / "intelligibility.png")
        fig.savefig(saved_ones[-1], facecolor="white")
        plt.close(fig)

    # 3. a summary in numbers
    print(f"{'loss':<10} {'start':>8} {'step 10k':>10} {'end':>8} {'drop':>7}")
    for key in present_ones:
        values = np.array([r[key] for r in history])
        at_10k = values[np.searchsorted(steps, 10_000)] if steps[-1] >= 10_000 else np.nan
        start, end = values[:2].mean(), values[-20:].mean()
        print(f"{key:<10} {start:>8.3f} {at_10k:>10.3f} {end:>8.3f} {(1 - end / start):>6.0%}")
    if cer:
        print("intelligibility (CER):", "  ".join(f"{p // 1000}k {v:.1%}" for p, v in cer.items()))
    return saved_ones


if __name__ == "__main__":
    for path in plots(Path(sys.argv[1])):
        print("saved", path)
