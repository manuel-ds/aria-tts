"""Training the model.

    uv run python -m aria.train --data DATA --output RUN [--steps N] [--batch B]

At each step:
  1. take a group (batch) of clips from the dataset;
  2. the model reads the phonemes and predicts durations, pitch, voicing, energy and envelopes;
     it computes the envelopes using the REAL prosody (teacher forcing);
  3. for a 1.6-second piece of each clip the synthesizer plays the predicted envelopes;
  4. the losses compare everything with the real values (durations, pitch…) and the real audio;
  5. backward pass and weight update.

Every so often it saves a checkpoint (to resume if interrupted) and a few test sentences in
RUN/samples/, to listen to the progress.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aria import audio
from aria.critics import Critics
from aria.dataset import read_manifest
from aria.legacy import convert_checkpoint
from aria.teacher import SIZE, word_groups
from aria.model import INDEX, PAUSES, Config, Voice, encode, expand
from aria.synth import analyze, spectral_distance_batch

PUNCTUATION_INDICES = [INDEX[p] for p in ",;:.!?…" if p in INDEX]
SEGMENT = 160  # frames played by the synthesizer for each clip: 1.6 seconds


# ---------------------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------------------


class Clips(torch.utils.data.Dataset):
    def __init__(self, folder: Path, split: str):
        self.folder = folder
        self.rows = [
            r for r in read_manifest(folder) if "discarded" not in r and "durations" in r and r["split"] == split
        ]
        self.sr = audio.SR  # the clips' sample rate: read from the first one
        if self.rows:
            import wave

            with wave.open(str(folder / "clip" / f"{self.rows[0]['id']}.wav"), "rb") as f:
                self.sr = f.getframerate()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        symbols, stresses, long_flags = encode(r["phonemes"])
        features = np.load(self.folder / "features" / f"{r['id']}.npz")
        x, _ = audio.read_wav(self.folder / "clip" / f"{r['id']}.wav")
        extra = {}
        vectors = self.folder / "teacher" / f"{r['id']}.npy"
        if vectors.exists():  # the BERT vectors, if aligned word by word
            v = np.load(vectors)
            if len(v) == len(word_groups(r["phonemes"])):
                extra["teacher"] = torch.tensor(v.astype(np.float32))
        return extra | {
            "id": r["id"],
            "symbols": torch.tensor(symbols),
            "stresses": torch.tensor(stresses),
            "long_flags": torch.tensor(long_flags),
            "durations": torch.tensor(r["durations"]),
            "f0": torch.tensor(features["f0"]),
            "voiced": torch.tensor(features["voiced"]),
            "energy": torch.tensor(features["energy"]),
            "audio": torch.tensor(x),
        }


def collect(elements: list[dict]) -> dict:
    """Puts together clips of different lengths, padding with zeros up to the longest."""
    def fill(key):
        return torch.nn.utils.rnn.pad_sequence([e[key] for e in elements], batch_first=True)

    batch = {k: fill(k) for k in ("symbols", "stresses", "long_flags", "durations", "f0", "voiced", "energy")}
    batch["audio"] = [e["audio"] for e in elements]
    batch["id"] = [e["id"] for e in elements]
    if any("teacher" in e for e in elements):
        words = max(len(e["teacher"]) for e in elements if "teacher" in e)
        batch["teacher"] = torch.zeros(len(elements), words, elements[0].get("teacher", next(
            e["teacher"] for e in elements if "teacher" in e)).shape[-1])  # fmt: skip
        batch["teacher_mask"] = torch.zeros(len(elements), words, dtype=torch.bool)
        for i, e in enumerate(elements):
            if "teacher" in e:
                batch["teacher"][i, : len(e["teacher"])] = e["teacher"]
                batch["teacher_mask"][i, : len(e["teacher"])] = True
    return batch


def stats(data: Clips, count: int = 200) -> dict:
    """The dataset's means and deviations, to normalize, and the mean envelope to start from."""
    log_f0, energy, cep = [], [], []
    for i in random.Random(0).sample(range(len(data)), min(count, len(data))):
        e = data[i]
        log_f0.append(torch.log(e["f0"][e["voiced"]]))
        energy.append(e["energy"])
        p = analyze(e["audio"].numpy(), data.sr)
        if p.voiced.any():
            cep.append(np.concatenate([p.cep_harmonic[p.voiced].mean(0), p.cep_noise.mean(0)]))
    log_f0, energy = torch.cat(log_f0), torch.cat(energy)
    return {
        "log_f0_mean": log_f0.mean().item(), "log_f0_std": log_f0.std().item(),
        "energy_mean": energy.mean().item(), "energy_std": energy.std().item(),
        "cep_mean": np.mean(cep, axis=0).tolist(), "sr": data.sr,
    }  # fmt: skip


# ---------------------------------------------------------------------------------------
# One training step
# ---------------------------------------------------------------------------------------


def losses(
    model: Voice, batch: dict, device: str, segment: int = SEGMENT,
    predicted_prosody: float = 0.0, segments: list | None = None, sound_weight: float = 2.0,
    teacher_weight: float = 0.5, melody_weight: float = 1.0,
) -> dict:
    """The losses of a batch.

    predicted_prosody: with this probability decoder B gets the PREDICTED melody instead of the
        real one, so it gets used to what it will really receive when speaking.
    segments: if it is a list, the (generated sound, real sound) pairs for the critics are added to it.
    """  # fmt: skip
    s, a, l = (batch[k].to(device) for k in ("symbols", "stresses", "long_flags"))
    durations = batch["durations"].to(device)
    h, log_durations, mask = model.read(s, a, l)

    # durations: compare predicted and real log(1 + duration)
    target = torch.log1p(durations.float())
    pause_loss = None
    if model.c.pause_yes_no:
        # pauses: "is it there or not?" as a yes/no; their length counts only when it is there
        pause = torch.isin(s, torch.tensor(sorted(PAUSES), device=device)) & mask
        counted = mask & (~pause | (durations > 0))
        duration_loss = F.mse_loss(log_durations[counted], target[counted])
        logit = model.pause_logit(h, mask)
        pause_loss = F.binary_cross_entropy_with_logits(logit[pause], (durations[pause] > 0).float())
    else:
        duration_loss = F.mse_loss(log_durations[mask], target[mask])

    # expansion with the REAL durations, then prosody
    h_frame, frame_mask = expand(h, durations)
    a_frame, predicted = model.prosody(h_frame, frame_mask)
    t = h_frame.shape[1]
    f0, voiced, energy = (batch[k][:, :t].to(device) for k in ("f0", "voiced", "energy"))
    real = model.normalize(f0, voiced, energy)
    m = frame_mask
    pitch_loss = F.l1_loss(predicted[..., 0][m], real[..., 0][m])
    voiced_loss = F.binary_cross_entropy_with_logits(predicted[..., 1][m], real[..., 1][m])
    energy_loss = F.l1_loss(predicted[..., 2][m], real[..., 2][m])

    # the melody painter: mix noise and the real melody at a random time t and learn the arrow
    # that goes from noise to melody. Only voiced frames count.
    melody_loss = None
    if model.painter is not None:
        x1 = real[..., 0]
        x0 = torch.randn_like(x1)
        t_flow = torch.rand(x1.shape[0], device=device)
        xt = (1 - t_flow[:, None]) * x0 + t_flow[:, None] * x1
        arrows = model.painter(xt, t_flow, a_frame)
        voiced_frames = m & voiced.bool()
        if voiced_frames.any():
            melody_loss = ((arrows - (x1 - x0)) ** 2)[voiced_frames].mean()

    # envelopes, usually with the REAL prosody (teacher forcing), and the sound of a piece of each clip
    input_b = real
    if predicted_prosody and random.random() < predicted_prosody:
        predicted_voiced = (predicted[..., 1] > 0).float()
        input_b = torch.stack([predicted[..., 0], predicted_voiced, predicted[..., 2]], dim=-1).detach()
    cep_a, cep_r, click = model.envelopes(a_frame, input_b, frame_mask)
    # a random piece of each clip, all the same length: so the whole batch is played at once
    n_frames = frame_mask.sum(1).tolist()
    length = min(segment, *n_frames)
    starts = [random.randint(0, n - length) for n in n_frames]
    rows = torch.arange(len(starts), device=device)[:, None]
    columns = torch.tensor(starts, device=device)[:, None] + torch.arange(length, device=device)

    def piece(v):
        return v[rows, columns]

    sounds = model.render_batch(piece(f0), piece(voiced), piece(cep_a), piece(cep_r),
                                None if click is None else piece(click), seed=random.randrange(1 << 30))  # fmt: skip
    n = sounds.shape[1]
    step = audio.step_of(model.c.sr)
    targets = torch.stack([x[i * step : i * step + n] for x, i in zip(batch["audio"], starts)]).to(device)
    sound_loss = spectral_distance_batch(sounds, targets, model.c.sr).mean()
    if segments is not None:
        segments.extend(zip(sounds, targets))

    total = duration_loss + pitch_loss + voiced_loss + energy_loss + sound_weight * sound_loss
    result = {"total": total, "durations": duration_loss, "pitch": pitch_loss, "voiced": voiced_loss,
                 "energy": energy_loss, "sound": sound_loss}  # fmt: skip
    if pause_loss is not None:
        result["total"] = result["total"] + pause_loss
        result["pauses"] = pause_loss
    if melody_loss is not None:
        result["total"] = result["total"] + melody_weight * melody_loss
        result["melody"] = melody_loss
    if model.c.teacher and "teacher" in batch:
        # the teacher: each word's state, translated, must "point" the same way as BERT's vector
        words, existing = model.word_states(h, s)
        target = batch["teacher"].to(device)
        n = min(words.shape[1], target.shape[1])
        valid_ones = existing[:, :n] & batch["teacher_mask"][:, :n].to(device)
        if valid_ones.any():
            translated = model.to_teacher(words[:, :n][valid_ones])
            loss = (1 - F.cosine_similarity(translated, target[:, :n][valid_ones], dim=-1)).mean()
            result["total"] = result["total"] + teacher_weight * loss
            result["teacher"] = loss
    return result


# ---------------------------------------------------------------------------------------
# The training loop
# ---------------------------------------------------------------------------------------


def lr_schedule(step: int, steps: int) -> float:
    """How large the learning rate is, relative to the maximum.

    First a gradual warmup (at the start the weights are random, better go slowly), then a
    cosine decay down to a tenth: towards the end only fine touches are made.
    """
    warmup = min(1000, max(steps // 10, 1))
    if step < warmup:
        return (step + 1) / warmup
    progress = min((step - warmup) / max(steps - warmup, 1), 1.0)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def save(obj: dict, path: Path) -> None:
    """An "atomic" save: writes to a temporary file and then renames it.

    Renaming is instantaneous, so whoever reads the file (or a restart halfway through saving)
    always finds either the complete old version or the complete new one, never half of one.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


@torch.no_grad()
def rebuild(model: Voice, element: dict) -> torch.Tensor:
    """Makes the model speak using the REAL durations and prosody of a dataset clip.

    This way we only hear how good the predicted envelopes are, without the duration and
    melody errors: the same situation as in training (teacher forcing).
    """
    model.eval()
    device = next(model.parameters()).device
    s, a, l, durations = (element[k][None].to(device) for k in ("symbols", "stresses", "long_flags", "durations"))
    h, _, _ = model.read(s, a, l)
    h_frame, mask = expand(h, durations)
    a_frame, _ = model.prosody(h_frame, mask)
    t = h_frame.shape[1]
    f0, voiced, energy = (element[k][None, :t].to(device) for k in ("f0", "voiced", "energy"))
    cep_a, cep_r, click = model.envelopes(a_frame, model.normalize(f0, voiced, energy), mask)
    model.train()
    return model.render(f0[0], voiced[0], cep_a[0], cep_r[0], None if click is None else click[0]).cpu()


@torch.no_grad()
def evaluate(model: Voice, data, device: str, batch: int = 16, for_melody: int = 40) -> dict:
    """The same losses as in training, but on clips the model never sees (validation).

    It also measures MONOTONY: for `for_melody` clips it compares the range of the melody
    predicted by the model (on its own, with its own durations) with the real one, in semitones.
    The result is the mean ratio: 1 = right range, 0.76 = a quarter flatter.
    """
    model.eval()
    state = random.getstate()
    random.seed(0)  # the same audio pieces every time: fairer comparisons
    sums, n_items = {}, 0
    for start in range(0, len(data), batch):
        b = collect([data[i] for i in range(start, min(start + batch, len(data)))])
        for k, v in losses(model, b, device).items():
            sums[k] = sums.get(k, 0.0) + v.item() * len(b["id"])
        n_items += len(b["id"])
    random.setstate(state)
    result = {k: v / n_items for k, v in sums.items()}

    ratios, painter_ratios, true_pauses, predicted_pauses = [], [], [], []
    for i in range(min(for_melody, len(data))):
        e = data[i]
        s, a, l = (e[k][None].to(device) for k in ("symbols", "stresses", "long_flags"))
        h, log_durations, text_mask = model.read(s, a, l)
        durations = model.predicted_durations(s, h, log_durations, text_mask)
        punctuation = torch.isin(s[0], torch.tensor(PUNCTUATION_INDICES, device=device))
        punctuation[-1] = False  # the end of the sentence doesn't count: there is always silence there
        true_pauses += e["durations"][punctuation.cpu()].tolist()
        predicted_pauses += durations[0][punctuation].cpu().tolist()
        h_frame, mask = expand(h, durations)
        a_frame, predicted = model.prosody(h_frame, mask)
        predicted_voiced = predicted[0, :, 1] > 0
        f0 = model.denormalize_f0(predicted[0, :, 0])[predicted_voiced].cpu().numpy()
        f0_true = e["f0"][e["voiced"]].numpy()
        if len(f0) > 10 and len(f0_true) > 10:
            pitch_range = lambda v: 12 * np.log2(np.percentile(v, 95) / np.percentile(v, 5))  # noqa: E731
            ratios.append(pitch_range(f0) / pitch_range(f0_true))
            if model.painter is not None:
                drawn = model.denormalize_f0(model.draw_melody(a_frame, seed=i)[0])[predicted_voiced]
                painter_ratios.append(pitch_range(drawn.cpu().numpy()) / pitch_range(f0_true))
    result["pitch_range"] = float(np.mean(ratios)) if ratios else float("nan")
    if painter_ratios:  # the same measure, with the melody drawn by the painter (temperature 1)
        result["painter_pitch_range"] = float(np.mean(painter_ratios))
    # the pauses inside the sentence (commas, full stops...): are they like the real ones? 1 = same, 0 = random
    result["pause_corr"] = (float(np.corrcoef(true_pauses, predicted_pauses)[0, 1])
                               if len(true_pauses) > 2 and np.std(predicted_pauses) > 0 else float("nan"))  # fmt: skip
    model.train()
    return result


def save_samples(model: Voice, data: Clips, folder: Path, n_items: int = 3) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for r in data.rows[:n_items]:
        y = model.speak(r["phonemes"]).numpy()
        audio.write_wav(folder / f"{r['id']}.wav", 0.9 * y / max(np.abs(y).max(), 1e-6), model.c.sr)
    (folder / "texts.txt").write_text("\n".join(f"{r['id']}: {r['text']}" for r in data.rows[:n_items]), encoding="utf-8")
    model.train()


def train(
    data: Path, output: Path, steps: int = 100_000, batch: int = 16, learning_rate: float = 3e-4,
    log_every: int = 50, sample_every: int = 2000, copy_every: int = 10_000, sample_split: str = "validation",
    device: str | None = None, gan: bool = False, start_from: Path | None = None,
    predicted_prosody: float = 0.0, adversarial_weight: float = 1.0, imitation_weight: float = 2.0,
    critics_lr: float = 2e-4, sound_weight: float = 2.0, click: int = 0, teacher: bool = False,
    teacher_weight: float = 0.5, melody_weight: float = 1.0, workers: int | None = None,
) -> Voice:  # fmt: skip
    """Training. With gan=True it is phase 2: the critics are added to the comparisons with the
    real values. start_from: an already trained model to start from (e.g. phase 1).
    click: for a new model, how many numbers for the shape of the vocal-fold click (e.g. 16).
    teacher: use the BERT vectors (DATA/teacher, aria.teacher) as a linguistic teacher, with
        weight teacher_weight. melody_weight: the weight of the melody painter.
    workers: how many processes prepare batches while the GPU works (8 by default on a GPU)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output.mkdir(parents=True, exist_ok=True)
    train_set = Clips(data, "train")
    sample_set = Clips(data, sample_split)
    print(f"{len(train_set)} training clips, {len(sample_set)} for the samples · device: {device}")

    ckpt_path = output / "last.pt"
    if ckpt_path.exists():
        ckpt = convert_checkpoint(torch.load(ckpt_path, map_location="cpu"))
        model = Voice(Config.from_saved(ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        start_step = ckpt["step"]
        print(f"resuming from step {start_step}")
    elif start_from:
        model = load(start_from)
        if teacher and not model.c.teacher:
            raise SystemExit(f"{start_from} was trained without the teacher: drop --teacher")
        start_step, ckpt = 0, None
        print(f"starting from {start_from} ({model.c.n_cep} numbers per envelope, "
              f"free noise: {'yes' if model.c.free_noise else 'no'}, click numbers: {model.c.click}, "
              f"pause yes/no: {'yes' if model.c.pause_yes_no else 'no'}, teacher: {model.c.teacher or 'no'}, "
              f"painter: {'yes' if model.c.generative_melody else 'no'})")
    else:
        stats_path = data / "stats.json"
        if not stats_path.exists():
            stats_path.write_text(json.dumps(stats(train_set)), encoding="utf-8")
        stat = json.loads(stats_path.read_text(encoding="utf-8"))
        model = Voice(Config(**(stat | {"teacher": SIZE if teacher else 0, "click": click})))
        start_step, ckpt = 0, None
    if model.c.sr != train_set.sr:
        raise SystemExit(f"the model works at {model.c.sr} Hz but the clips are {train_set.sr} Hz: "
                         "a new model is needed (or stats.json rebuilt for this dataset)")  # fmt: skip
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), weight_decay=0.01)
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    critics = critics_optimizer = None
    if gan:
        critics = Critics(model.c.sr).to(device).train()
        critics_optimizer = torch.optim.AdamW(critics.parameters(), lr=critics_lr, betas=(0.8, 0.99))
        if ckpt and "critics" in ckpt:
            critics.load_state_dict(ckpt["critics"])
            critics_optimizer.load_state_dict(ckpt["critics_optimizer"])

    # while the GPU takes a step, the "workers" read from disk and prepare the next batches
    gpu = device == "cuda"
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch, shuffle=True, collate_fn=collect, num_workers=workers or (8 if gpu else 2),
        drop_last=True, persistent_workers=True, pin_memory=gpu, prefetch_factor=4,
    )  # fmt: skip
    history_path = output / "history.json"
    history = json.loads(history_path.read_text()) if ckpt and history_path.exists() else []
    validation = Clips(data, "validation")
    val_path = output / "validation.json"
    val_history = json.loads(val_path.read_text()) if ckpt and val_path.exists() else []

    def log_validation(step):
        if len(validation):
            val_history.append({"step": step, **evaluate(model, validation, device)})
            val_path.write_text(json.dumps(val_history))
            row = "  ".join(f"{k} {v:.3f}" for k, v in val_history[-1].items() if k != "step")
            print(f"validation at step {step}:  {row}", flush=True)

    if not ckpt:
        log_validation(start_step)  # the starting point
    step, start, means = start_step, time.time(), {}
    waiting, ready = 0.0, time.time()  # waiting: time spent waiting for data instead of learning
    while step < steps:
        for b in loader:
            waiting += time.time() - ready
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * lr_schedule(step, steps)
            segments = [] if gan else None
            p = losses(model, b, device, predicted_prosody=predicted_prosody, segments=segments,
                        teacher_weight=teacher_weight, melody_weight=melody_weight,
                        sound_weight=sound_weight)
            if gan:
                # all pieces at the same length, to give them to the critics together
                n = min(len(fake) for fake, _ in segments)
                fakes = torch.stack([fake[:n] for fake, _ in segments])
                reals = torch.stack([real[:n] for _, real in segments])
                # 1. the critics learn to tell real from generated
                critics_loss = critics.critics_loss(reals, fakes)
                critics_optimizer.zero_grad(set_to_none=True)
                critics_loss.backward()
                torch.nn.utils.clip_grad_norm_(critics.parameters(), 1.0)
                critics_optimizer.step()
                # 2. the model learns to fool them (the critics stay frozen)
                critics.requires_grad_(False)
                adversarial, imitation = critics.generator_losses(reals, fakes)
                critics.requires_grad_(True)
                p["total"] = p["total"] + adversarial_weight * adversarial + imitation_weight * imitation
                p.update(critics=critics_loss.detach(), adversarial=adversarial, imitation=imitation)
            optimizer.zero_grad(set_to_none=True)
            p["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            for k, v in p.items():
                means[k] = means.get(k, 0.0) + v.item() / log_every
            if step % log_every == 0:
                row = "  ".join(f"{k} {v:.3f}" for k, v in means.items())
                at_step = (time.time() - start) / (step - start_step)
                print(f"step {step:>6}  {row}  ({at_step:.2f} s/step, data wait {waiting / log_every:.2f})", flush=True)
                history.append({"step": step, **means})
                means, waiting = {}, 0.0
            if step % sample_every == 0 or step == steps:
                # last.pt: everything needed to resume (weights + optimizer, ~60 MB)
                full = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": step, "config": model.config()}  # fmt: skip
                if gan:
                    full |= {"critics": critics.state_dict(), "critics_optimizer": critics_optimizer.state_dict()}
                save(full, ckpt_path)
                # model.pt: only the weights, what is needed to make the model speak (~20 MB)
                save({"model": model.state_dict(), "step": step,
                       "config": model.config()}, output / "model.pt")  # fmt: skip
                if step % copy_every == 0:  # a backup copy that is never overwritten
                    shutil.copy(ckpt_path, output / f"step_{step:06d}.pt")
                save_samples(model, sample_set, output / "samples" / f"step_{step:06d}")
                history_path.write_text(json.dumps(history))
                log_validation(step)
            if step >= steps:
                break
            ready = time.time()
    return model


def load(path: Path) -> Voice:
    """Loads a saved model: a published one (name.safetensors, with its configuration in
    name.json next to it) or a training checkpoint (model.pt, last.pt or a step_XXXXXX.pt copy).
    Checkpoints saved by the first, Italian-named versions of the code are converted on the fly
    (aria.legacy)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        model = Voice(Config.from_saved(json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))))
        model.load_state_dict(load_file(path))
        return model.eval()
    saved = convert_checkpoint(torch.load(path, map_location="cpu"))
    model = Voice(Config.from_saved(saved["config"]))
    model.load_state_dict(saved["model"])
    return model.eval()


def export(model: Voice, path: Path) -> None:
    """Saves a model for publishing: the weights in path (.safetensors, a safe format with no
    code inside) and the configuration in a .json file next to it."""
    from safetensors.torch import save_file

    path = Path(path)
    weights = {k: v.contiguous() for k, v in model.state_dict().items() if not k.startswith("to_teacher.")}
    save_file(weights, path)
    config = model.config() | {"teacher": 0}  # the link to the teacher only matters during training
    path.with_suffix(".json").write_text(json.dumps(config, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aria.train", description="Trains the model.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--sample-every", type=int, default=2000)
    parser.add_argument("--sample-split", default="validation")
    parser.add_argument("--gan", action="store_true", help="phase 2: adds the critics")
    parser.add_argument("--start-from", type=Path, help="an already trained model to start from")
    parser.add_argument("--predicted-prosody", type=float, default=0.0,
                        help="probability of giving decoder B the predicted melody instead of the real one")
    parser.add_argument("--adversarial-weight", type=float, default=1.0)
    parser.add_argument("--imitation-weight", type=float, default=2.0)
    parser.add_argument("--sound-weight", type=float, default=2.0, help="weight of the spectral comparison")
    parser.add_argument("--click", type=int, default=0, help="new model: numbers for the click shape (e.g. 16)")
    parser.add_argument("--teacher", action="store_true",
                        help="use the BERT vectors in DATA/teacher as a linguistic teacher")
    parser.add_argument("--teacher-weight", type=float, default=0.5)
    parser.add_argument("--melody-weight", type=float, default=1.0)
    parser.add_argument("--workers", type=int, help="processes that prepare the batches (8 by default on a GPU)")
    args = parser.parse_args()
    train(args.data, args.output, args.steps, args.batch, args.learning_rate,
             sample_every=args.sample_every, sample_split=args.sample_split, gan=args.gan,
             start_from=args.start_from, predicted_prosody=args.predicted_prosody,
             adversarial_weight=args.adversarial_weight, imitation_weight=args.imitation_weight,
             sound_weight=args.sound_weight, click=args.click, teacher=args.teacher,
             teacher_weight=args.teacher_weight, melody_weight=args.melody_weight,
             workers=args.workers)  # fmt: skip


if __name__ == "__main__":
    main()
