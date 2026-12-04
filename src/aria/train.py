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
from aria.emotion import EMOTIONS, class_index, nearest
from aria.emotion import SIZE as EMOTION_SIZE
from aria.legacy import convert_checkpoint
from aria.teacher import SIZE, word_groups
from aria.model import INDEX, PAUSES, Config, Voice, encode, expand, is_emotion_param
from aria.synth import analyze, spectral_distance_batch

PUNCTUATION_INDICES = [INDEX[p] for p in ",;:.!?…" if p in INDEX]
SEGMENT = 160  # frames played by the synthesizer for each clip: 1.6 seconds
# the emotional clips (aria.emotion / generate_emotions_v2.py): VoiceDesign "actresses" converted to
# our voice. With prosody_only_actresses they teach only the acting, not how sounds are pronounced
ACTRESS_ORIGINS = ("emotion", "neutral_vc", "decoupled")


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
        if "emotion" in r:  # aria.emotion: the clip's emotion, and whether the text says it too
            emo_name = r["emotion"]
            extra["emotion"] = torch.tensor(EMOTIONS[emo_name], dtype=torch.float32)
            extra["emotion_class"] = class_index(emo_name)
            extra["text_emotion"] = r.get("origin") != "decoupled"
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
            "actress": r.get("origin") in ACTRESS_ORIGINS,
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
    batch["actress"] = torch.tensor([bool(e.get("actress", False)) for e in elements])
    if any("emotion" in e for e in elements):  # clips without a label count as neutral
        batch["emotion"] = torch.stack([e.get("emotion", torch.zeros(EMOTION_SIZE)) for e in elements])
        batch["emotion_class"] = torch.tensor([e.get("emotion_class", 0) for e in elements], dtype=torch.long)
        batch["text_emotion"] = torch.tensor([e.get("text_emotion", True) for e in elements])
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
    teacher_weight: float = 0.5, melody_weight: float = 1.0, emotion_weight: float = 1.0,
    emotion_dropout: float = 0.0, prosody_weight: float = 1.0, prosody_only_actresses: bool = False,
) -> dict:
    """The losses of a batch.

    predicted_prosody: with this probability decoder B gets the PREDICTED melody instead of the
        real one, so it gets used to what it will really receive when speaking.
    segments: if it is a list, the (generated sound, real sound) pairs for the critics are added to it.
    emotion_dropout: probability of zeroing the emotion vector during training (for CFG).
    prosody_weight: multiplier on duration, pause, pitch and energy losses.
    prosody_only_actresses: the actresses' clips (batch["actress"]) teach only the acting: melody,
        loudness, pauses and the overall speed (the mean length of the sounds), not how each sound
        is pronounced: no sound loss, no critics, no voicing, no length of each single sound. Their
        diction (an Asian accent, a soft R) stays out; our voice's clips teach the sound.
    """  # fmt: skip
    s, a, l = (batch[k].to(device) for k in ("symbols", "stresses", "long_flags"))
    durations = batch["durations"].to(device)
    actress = batch.get("actress", torch.zeros(len(s), dtype=torch.bool)).to(device) if prosody_only_actresses \
        else torch.zeros(len(s), dtype=torch.bool, device=device)  # fmt: skip
    native = ~actress
    emotion = emotion_in = None
    if model.c.emotion:
        emotion = batch["emotion"].to(device) if "emotion" in batch else torch.zeros(len(s), model.c.emotion, device=device)
        if model.training and emotion_dropout > 0:
            drop = torch.rand(len(s), 1, device=device) < emotion_dropout
            emotion_in = torch.where(drop, torch.zeros_like(emotion), emotion)
        else:
            emotion_in = emotion
    h, log_durations, mask, text_h, guess, cond = model.read(s, a, l, emotion=emotion_in, details=True)

    # durations: compare predicted and real log(1 + duration)
    target = torch.log1p(durations.float())
    pause_loss = None
    if model.c.pause_yes_no:
        pause = torch.isin(s, torch.tensor(sorted(PAUSES), device=device)) & mask
        counted = mask & (~pause | (durations > 0))
        logit = model.pause_logit(h, mask, cond)
        pause_loss = F.binary_cross_entropy_with_logits(logit[pause], (durations[pause] > 0).float())
    else:
        counted = mask
    each = counted & native[:, None]
    duration_loss = F.mse_loss(log_durations[each], target[each]) if each.any() else log_durations.sum() * 0
    if actress.any():  # the actresses: only the mean length of their sounds (how fast), not the rhythm
        n = counted.sum(1).clamp(min=1)
        speed = lambda x: (x * counted).sum(1) / n  # noqa: E731
        duration_loss = duration_loss + F.mse_loss(speed(log_durations)[actress], speed(target)[actress])

    # expansion with the REAL durations, then prosody
    h_frame, frame_mask = expand(h, durations)
    a_frame, predicted = model.prosody(h_frame, frame_mask, cond)
    t = h_frame.shape[1]
    f0, voiced, energy = (batch[k][:, :t].to(device) for k in ("f0", "voiced", "energy"))
    real = model.normalize(f0, voiced, energy)
    m = frame_mask
    pitch_loss = F.l1_loss(predicted[..., 0][m], real[..., 0][m])
    mv = m & native[:, None]  # voicing is diction (e.g. vowels whispered between two voiceless consonants)
    voiced_loss = F.binary_cross_entropy_with_logits(predicted[..., 1][mv], real[..., 1][mv]) if mv.any() \
        else predicted.sum() * 0  # fmt: skip
    energy_loss = F.l1_loss(predicted[..., 2][m], real[..., 2][m])

    # the melody painter: mix noise and the real melody at a random time t and learn the arrow
    melody_loss = None
    if model.painter is not None:
        x1 = real[..., 0]
        x0 = torch.randn_like(x1)
        t_flow = torch.rand(x1.shape[0], device=device)
        xt = (1 - t_flow[:, None]) * x0 + t_flow[:, None] * x1
        arrows = model.painter(xt, t_flow, a_frame, cond)
        voiced_frames = m & voiced.bool()
        if voiced_frames.any():
            melody_loss = ((arrows - (x1 - x0)) ** 2)[voiced_frames].mean()

    # envelopes, usually with the REAL prosody (teacher forcing), and the sound of a piece of each clip
    input_b = real
    if predicted_prosody and random.random() < predicted_prosody:
        predicted_voiced = (predicted[..., 1] > 0).float()
        input_b = torch.stack([predicted[..., 0], predicted_voiced, predicted[..., 2]], dim=-1).detach()
    cep_a, cep_r, click = model.envelopes(a_frame, input_b, frame_mask, cond)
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
    distances = spectral_distance_batch(sounds, targets, model.c.sr)
    sound_loss = distances[native].mean() if native.any() else distances.sum() * 0
    if segments is not None:
        segments.extend(pair for pair, ours in zip(zip(sounds, targets), native.tolist()) if ours)

    total = prosody_weight * (duration_loss + pitch_loss + energy_loss) + voiced_loss + sound_weight * sound_loss
    result = {"total": total, "durations": duration_loss, "pitch": pitch_loss, "voiced": voiced_loss,
                 "energy": energy_loss, "sound": sound_loss}  # fmt: skip
    if pause_loss is not None:
        result["total"] = result["total"] + prosody_weight * pause_loss
        result["pauses"] = pause_loss
    if melody_loss is not None:
        result["total"] = result["total"] + melody_weight * melody_loss
        result["melody"] = melody_loss
    if guess is not None:
        said = batch["text_emotion"].to(device) if "text_emotion" in batch else torch.ones(len(s), dtype=torch.bool, device=device)
        if said.any():
            if model.c.emotion_film:
                if "emotion_class" in batch:
                    cls_target = batch["emotion_class"].to(device)[said]
                else:
                    # derive class index from one-hot / zero vector
                    e_said = emotion[said]
                    peak, argmax = e_said.max(dim=-1)
                    cls_target = torch.where(peak > 0.35, argmax + 1, torch.zeros_like(argmax))
                loss = F.cross_entropy(guess[said], cls_target)
            else:
                loss = F.mse_loss(guess[said], emotion[said])
            result["total"] = result["total"] + emotion_weight * loss
            result["emotion"] = loss
    if model.c.teacher and "teacher" in batch and any(p.requires_grad for p in model.encoder.parameters()):
        words, existing = model.word_states(text_h, s)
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
    """First a gradual warmup, then a cosine decay down to a tenth."""
    warmup = min(1000, max(steps // 10, 1))
    if step < warmup:
        return (step + 1) / warmup
    progress = min((step - warmup) / max(steps - warmup, 1), 1.0)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def save(obj: dict, path: Path) -> None:
    """An "atomic" save: writes to a temporary file and then renames it."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


@torch.no_grad()
def rebuild(model: Voice, element: dict) -> torch.Tensor:
    """Makes the model speak using the REAL durations and prosody of a dataset clip."""
    model.eval()
    device = next(model.parameters()).device
    s, a, l, durations = (element[k][None].to(device) for k in ("symbols", "stresses", "long_flags", "durations"))
    e = element["emotion"][None].to(device) if (model.c.emotion and "emotion" in element) else None
    h, _, _, _, _, cond = model.read(s, a, l, emotion=e, details=True)
    h_frame, mask = expand(h, durations)
    a_frame, _ = model.prosody(h_frame, mask, cond)
    t = h_frame.shape[1]
    f0, voiced, energy = (element[k][None, :t].to(device) for k in ("f0", "voiced", "energy"))
    cep_a, cep_r, click = model.envelopes(a_frame, model.normalize(f0, voiced, energy), mask, cond)
    model.train()
    return model.render(f0[0], voiced[0], cep_a[0], cep_r[0], None if click is None else click[0]).cpu()


@torch.no_grad()
def evaluate(model: Voice, data, device: str, batch: int = 16, for_melody: int = 40, for_pauses: int = 600) -> dict:
    """The same losses as in training, on validation clips, plus prosody and emotion metrics."""
    model.eval()
    state = random.getstate()
    random.seed(0)
    sums, n_items = {}, 0
    for start in range(0, len(data), batch):
        b = collect([data[i] for i in range(start, min(start + batch, len(data)))])
        for k, v in losses(model, b, device).items():
            sums[k] = sums.get(k, 0.0) + v.item() * len(b["id"])
        n_items += len(b["id"])
    random.setstate(state)
    result = {k: v / n_items for k, v in sums.items()}

    # pauses at the punctuation inside the sentences (not the final mark), on many clips: does the
    # model pause where the voice paused? (accuracy of pause yes/no, correlation of the lengths)
    true_pauses, predicted_pauses = [], []
    for i in range(min(for_pauses, len(data))):
        e = data[i]
        s, a, l = (e[k][None].to(device) for k in ("symbols", "stresses", "long_flags"))
        emo_in = e["emotion"][None].to(device) if (model.c.emotion and "emotion" in e) else None
        h, log_durations, text_mask, _, _, cond = model.read(s, a, l, emotion=emo_in, details=True)
        durations = model.predicted_durations(s, h, log_durations, text_mask, cond=cond)
        punctuation = torch.isin(s[0], torch.tensor(PUNCTUATION_INDICES, device=device))
        punctuation[-1] = False
        true_pauses += e["durations"][punctuation.cpu()].tolist()
        predicted_pauses += durations[0][punctuation].cpu().tolist()

    ratios, painter_ratios = [], []
    for i in range(min(for_melody, len(data))):
        e = data[i]
        s, a, l = (e[k][None].to(device) for k in ("symbols", "stresses", "long_flags"))
        emo_in = e["emotion"][None].to(device) if (model.c.emotion and "emotion" in e) else None
        h, log_durations, text_mask, _, _, cond = model.read(s, a, l, emotion=emo_in, details=True)
        durations = model.predicted_durations(s, h, log_durations, text_mask, cond=cond)
        h_frame, mask = expand(h, durations)
        a_frame, predicted = model.prosody(h_frame, mask, cond)
        predicted_voiced = predicted[0, :, 1] > 0
        f0 = model.denormalize_f0(predicted[0, :, 0])[predicted_voiced].cpu().numpy()
        f0_true = e["f0"][e["voiced"]].numpy()
        if len(f0) > 10 and len(f0_true) > 10:
            pitch_range = lambda v: 12 * np.log2(np.percentile(v, 95) / np.percentile(v, 5))  # noqa: E731
            ratios.append(pitch_range(f0) / pitch_range(f0_true))
            if model.painter is not None:
                drawn = model.denormalize_f0(model.draw_melody(a_frame, seed=i, cond=cond)[0])[predicted_voiced]
                painter_ratios.append(pitch_range(drawn.cpu().numpy()) / pitch_range(f0_true))
    result["pitch_range"] = float(np.mean(ratios)) if ratios else float("nan")
    if painter_ratios:
        result["painter_pitch_range"] = float(np.mean(painter_ratios))
    result["pause_corr"] = (float(np.corrcoef(true_pauses, predicted_pauses)[0, 1])
                               if len(true_pauses) > 2 and np.std(predicted_pauses) > 0 else float("nan"))  # fmt: skip
    if true_pauses:
        result["pause_accuracy"] = float(np.mean([(t > 0) == (q > 0) for t, q in zip(true_pauses, predicted_pauses)]))
    if model.c.emotion:
        right = []
        for r in getattr(data, "rows", []):
            if r.get("emotion", "neutral") != "neutral" and r.get("origin") != "decoupled":
                s, a, l = (torch.tensor([v], device=device) for v in encode(r["phonemes"]))
                mask = s != 0
                text = model.encoder(model.emb_symbol(s) + model.emb_stress(a) + model.emb_long(l), mask)
                if model.c.emotion_film:
                    pred_cls = int(model.emotion_logits(text, mask)[0].argmax().item())
                    right.append(pred_cls == class_index(r["emotion"]))
                else:
                    guess = model.guess_emotion(text, mask)[0].tolist()
                    right.append(nearest(guess) == r["emotion"])
        if right:
            result["emotion_accuracy"] = float(np.mean(right))
        # How strongly does switching from neutral -> target emotion move pitch (Hz) & duration (%)?
        hz_shifts, dur_shifts = [], []
        probe_rows = [r for r in getattr(data, "rows", []) if r.get("emotion", "neutral") != "neutral"][:30]
        for r in probe_rows:
            s, a, l = (torch.tensor([v], device=device) for v in encode(r["phonemes"]))
            pitches, durs = [], []
            for e_vec in (EMOTIONS[r["emotion"]], EMOTIONS["neutral"]):
                h, log_d, text_mask, _, _, cond = model.read(
                    s, a, l, emotion=torch.tensor([e_vec], dtype=torch.float32, device=device), details=True
                )
                d = model.predicted_durations(s, h, log_d, text_mask, cond=cond)
                durs.append(float(d.sum().item()))
                h_frame, mask = expand(h, d)
                _, pros = model.prosody(h_frame, mask, cond)
                voiced = pros[0, :, 1] > 0
                pitches.append(model.denormalize_f0(pros[0, :, 0])[voiced].mean().item() if voiced.any() else float("nan"))
            hz_shifts.append(abs(pitches[0] - pitches[1]))
            if durs[1] > 0:
                dur_shifts.append(100.0 * abs(durs[0] - durs[1]) / durs[1])
        if hz_shifts:
            result["emo_hz"] = float(np.nanmean(hz_shifts))
        if dur_shifts:
            result["emo_dur_pct"] = float(np.nanmean(dur_shifts))
    model.train()
    return result


def save_samples(model: Voice, data: Clips, folder: Path, n_items: int = 3) -> None:
    """A few sentences spoken by the model on its own; with emotions, also some emotional ones."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = data.rows[:n_items]
    if model.c.emotion:
        rows = rows + [r for r in data.rows if r.get("emotion", "neutral") != "neutral" and r not in rows][:n_items]
    lines = []
    for r in rows:
        emo_target = EMOTIONS[r["emotion"]] if (model.c.emotion and "emotion" in r) else None
        y = model.speak(r["phonemes"], emotion=emo_target).numpy()
        audio.write_wav(folder / f"{r['id']}.wav", 0.9 * y / max(np.abs(y).max(), 1e-6), model.c.sr)
        heard = model.emotion_of(r["phonemes"])
        lines.append(f"{r['id']}: {r['text']}" + (f"  [{r.get('emotion', 'neutral')} → read as {nearest(heard)}]" if heard else ""))
    (folder / "texts.txt").write_text("\n".join(lines), encoding="utf-8")
    model.train()


# The parts that decide WHAT to say and HOW (reading, durations, pauses, pitch, melody) and the
# validation losses that judge them. In v3 these got worse on new sentences after ~10k steps
# (pauses 0.12 → 0.30, memorized), while the sound kept improving until the end.
PROSODY_PARTS = ("emb_symbol", "emb_stress", "emb_long", "encoder", "durations", "decoder_a", "prosody_head",
                 "painter", "to_teacher")  # fmt: skip
PROSODY_LOSSES = ("durations", "pauses", "pitch", "melody")


def prosody_parameters(model: Voice) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in model.named_parameters() if n.split(".")[0] in PROSODY_PARTS}


def freeze_prosody(model: Voice) -> None:
    """Locks the prosody parts: from here on only the sound parts (decoder_b, envelopes) learn."""
    for p in prosody_parameters(model).values():
        p.requires_grad_(False)


def freeze_encoder(model: Voice) -> None:
    """Locks embeddings, text encoder and teacher projection so Italian phonetics stay intact
    and downstream decoders must obey the AdaLN / FiLM emotion conditioning."""
    for mod in (model.emb_symbol, model.emb_stress, model.emb_long, model.encoder, model.to_teacher):
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad_(False)


def train(
    data: Path, output: Path, steps: int = 100_000, batch: int = 16, learning_rate: float = 3e-4,
    log_every: int = 50, sample_every: int = 2000, copy_every: int = 10_000, sample_split: str = "validation",
    device: str | None = None, gan: bool = False, start_from: Path | None = None,
    predicted_prosody: float = 0.0, adversarial_weight: float = 1.0, imitation_weight: float = 2.0,
    critics_lr: float = 2e-4, sound_weight: float = 2.0, click: int = 0, teacher: bool = False,
    teacher_weight: float = 0.5, melody_weight: float = 1.0, workers: int | None = None,
    emotion: bool = False, emotion_share: float = 0.4, emotion_weight: float = 1.0,
    critics_from: Path | None = None, emotion_lr: float = 1.0, decoupled_share: float | None = None,
    freeze_text_encoder: bool = False, emotion_dropout: float = 0.15, prosody_weight: float = 1.0,
    prosody_patience: int = 0, freeze_prosody_parts: bool = False, prosody_only_actresses: bool = False,
) -> Voice:  # fmt: skip
    """Training loop supporting Phase 1, Phase 2 (GAN), and two-stage FiLM/CFG emotion fine-tuning.

    prosody_patience: if > 0, when the prosody losses on validation (PROSODY_LOSSES) have not
    improved for this many validations, the prosody parts go back to their best state and stop
    learning ("early stopping" for them only); the sound parts go on until `steps`.
    freeze_prosody_parts: the prosody parts never learn (e.g. the GAN after such a phase 1)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    output.mkdir(parents=True, exist_ok=True)
    train_set = Clips(data, "train")
    sample_set = Clips(data, sample_split)
    emotional = [r.get("emotion", "neutral") != "neutral" for r in train_set.rows]
    print(f"{len(train_set)} training clips ({sum(emotional)} emotional), {len(sample_set)} for the samples · device: {device}")
    if prosody_only_actresses:
        n_act = sum(r.get("origin") in ACTRESS_ORIGINS for r in train_set.rows)
        print(f"the {n_act} actresses' clips teach only the acting (melody, loudness, pauses, speed), not the diction")

    ckpt_path = output / "last.pt"
    if ckpt_path.exists():
        ckpt = convert_checkpoint(torch.load(ckpt_path, map_location="cpu"))
        model = Voice(Config.from_saved(ckpt["config"]))
        model.load_state_dict(ckpt["model"])
        start_step = ckpt["step"]
        print(f"resuming from step {start_step}")
    elif start_from:
        model = load(start_from)
        if teacher and not model.c.teacher and not freeze_text_encoder:
            raise SystemExit(f"{start_from} was trained without the teacher: drop --teacher")
        start_step, ckpt = 0, None
        print(f"starting from {start_from} ({model.c.n_cep} numbers per envelope, "
              f"free noise: {'yes' if model.c.free_noise else 'no'}, click numbers: {model.c.click}, "
              f"pause yes/no: {'yes' if model.c.pause_yes_no else 'no'}, teacher: {model.c.teacher or 'no'}, "
              f"painter: {'yes' if model.c.generative_melody else 'no'}, "
              f"emotion: {model.c.emotion}{'+film' if model.c.emotion_film else ''})")
    else:
        stats_path = data / "stats.json"
        if not stats_path.exists():
            stats_path.write_text(json.dumps(stats(train_set)), encoding="utf-8")
        stat = json.loads(stats_path.read_text(encoding="utf-8"))
        model = Voice(Config(**(stat | {"teacher": SIZE if teacher else 0, "click": click,
                                        "emotion": EMOTION_SIZE if emotion else 0,
                                        "emotion_film": bool(emotion)})))  # fmt: skip
        start_step, ckpt = 0, None
    if emotion and not model.c.emotion:
        model = with_emotions(model)
        n_new = sum(p.numel() for n, p in model.named_parameters() if is_emotion_param(n))
        print(f"emotions added (FiLM/AdaLN): {n_new:,} new parameters")
    if freeze_text_encoder:
        freeze_encoder(model)
        print("text encoder frozen (embeddings + encoder locked)")
    if (prosody_patience or freeze_prosody_parts) and model.c.emotion:
        raise SystemExit("freezing the prosody parts would also freeze the emotion FiLM layers inside them")
    prosody_frozen_at = ckpt.get("prosody_frozen_at") if ckpt else None
    if freeze_prosody_parts:  # before the optimizer: it never sees them
        freeze_prosody(model)
        print("prosody parts frozen: only the sound learns")
    if model.c.sr != train_set.sr:
        raise SystemExit(f"the model works at {model.c.sr} Hz but the clips are {train_set.sr} Hz: "
                         "a new model is needed (or stats.json rebuilt for this dataset)")  # fmt: skip
    model.to(device).train()
    base_params = [p for n, p in model.named_parameters() if p.requires_grad and not is_emotion_param(n)]
    emotion_params = [p for n, p in model.named_parameters() if p.requires_grad and is_emotion_param(n)]
    groups = []
    if base_params:
        groups.append({"params": base_params})
    if emotion_params:
        if emotion_lr != 1.0 or not base_params:
            groups.append({"params": emotion_params, "scale": emotion_lr, "weight_decay": 0.0})
        else:
            groups[0]["params"] += emotion_params
    optimizer = torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.98), weight_decay=0.01)
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if prosody_frozen_at is not None and not freeze_prosody_parts:  # after: the optimizer had them when saved
        freeze_prosody(model)
        print(f"prosody parts frozen since step {prosody_frozen_at}: only the sound learns")
    critics = critics_optimizer = None
    if gan:
        critics = Critics(model.c.sr).to(device).train()
        critics_optimizer = torch.optim.AdamW(critics.parameters(), lr=critics_lr, betas=(0.8, 0.99))
        if ckpt and "critics" in ckpt:
            critics.load_state_dict(ckpt["critics"])
            critics_optimizer.load_state_dict(ckpt["critics_optimizer"])
        elif critics_from:
            critics.load_state_dict(torch.load(critics_from, map_location="cpu")["critics"])
            print(f"critics from {critics_from}")

    gpu = device == "cuda"
    sampler = None
    if model.c.emotion and any(emotional) and not all(emotional):
        decoupled = [r.get("origin") == "decoupled" for r in train_set.rows]
        n_emo, n_dec = sum(emotional), sum(decoupled)
        w_neutral = (1 - emotion_share) / (len(emotional) - n_emo)
        if decoupled_share is not None and 0 < n_dec < n_emo:
            w_dec = emotion_share * decoupled_share / n_dec
            w_text = emotion_share * (1 - decoupled_share) / (n_emo - n_dec)
        else:
            w_dec = w_text = emotion_share / n_emo
        weights = torch.tensor([(w_dec if d else w_text) if e else w_neutral for e, d in zip(emotional, decoupled)],
                               dtype=torch.double)  # fmt: skip
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(train_set), replacement=True)
    loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch, shuffle=sampler is None, sampler=sampler, collate_fn=collect,
        num_workers=workers or (8 if gpu else 2), drop_last=True, persistent_workers=True, pin_memory=gpu,
        prefetch_factor=4,
    )  # fmt: skip
    history_path = output / "history.json"
    history = json.loads(history_path.read_text()) if ckpt and history_path.exists() else []
    validation = Clips(data, "validation")
    val_path = output / "validation.json"
    val_history = json.loads(val_path.read_text()) if ckpt and val_path.exists() else []

    best = {"score": float("inf"), "step": None, "state": None, "since": 0}

    def log_validation(step):
        nonlocal prosody_frozen_at
        if len(validation):
            val_history.append({"step": step, **evaluate(model, validation, device)})
            val_path.write_text(json.dumps(val_history))
            row = "  ".join(f"{k} {v:.3f}" for k, v in val_history[-1].items() if k != "step")
            print(f"validation at step {step}:  {row}", flush=True)
        if not prosody_patience or prosody_frozen_at is not None or not len(validation) or step == 0:
            return
        score = sum(val_history[-1].get(k, 0.0) for k in PROSODY_LOSSES)
        if score < best["score"]:
            best.update(score=score, step=step, since=0,
                        state={n: q.detach().clone() for n, q in prosody_parameters(model).items()})
        else:
            best["since"] += 1
        if best["since"] >= prosody_patience:
            with torch.no_grad():
                for n, q in prosody_parameters(model).items():
                    q.copy_(best["state"][n])
            freeze_prosody(model)
            prosody_frozen_at = step
            (output / "prosody_frozen.json").write_text(json.dumps({"best_step": best["step"], "frozen_at": step,
                                                                    "score": best["score"]}))  # fmt: skip
            print(f"prosody parts: best at step {best['step']} ({best['score']:.3f}), no better for "
                  f"{prosody_patience} validations: back to that state and frozen; the sound goes on", flush=True)

    if not ckpt:
        log_validation(start_step)
    step, start, means = start_step, time.time(), {}
    waiting, ready = 0.0, time.time()
    eff_drop = emotion_dropout if model.c.emotion else 0.0
    while step < steps:
        for b in loader:
            waiting += time.time() - ready
            for group in optimizer.param_groups:
                group["lr"] = learning_rate * lr_schedule(step, steps) * group.get("scale", 1.0)
            segments = [] if gan else None
            p = losses(model, b, device, predicted_prosody=predicted_prosody, segments=segments,
                       teacher_weight=teacher_weight, melody_weight=melody_weight,
                       sound_weight=sound_weight, emotion_weight=emotion_weight,
                       emotion_dropout=eff_drop, prosody_weight=prosody_weight,
                       prosody_only_actresses=prosody_only_actresses)
            if gan and segments:  # (with prosody_only_actresses a batch of only actresses has none)
                n = min(len(fake) for fake, _ in segments)
                fakes = torch.stack([fake[:n] for fake, _ in segments])
                reals = torch.stack([real[:n] for _, real in segments])
                critics_loss = critics.critics_loss(reals, fakes)
                critics_optimizer.zero_grad(set_to_none=True)
                critics_loss.backward()
                torch.nn.utils.clip_grad_norm_(critics.parameters(), 1.0)
                critics_optimizer.step()
                critics.requires_grad_(False)
                adversarial, imitation = critics.generator_losses(reals, fakes)
                critics.requires_grad_(True)
                p["total"] = p["total"] + adversarial_weight * adversarial + imitation_weight * imitation
                p.update(critics=critics_loss.detach(), adversarial=adversarial, imitation=imitation)
            optimizer.zero_grad(set_to_none=True)
            p["total"].backward()
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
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
                full = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step, "config": model.config()}  # fmt: skip
                if gan:
                    full |= {"critics": critics.state_dict(), "critics_optimizer": critics_optimizer.state_dict()}
                if prosody_frozen_at is not None:
                    full["prosody_frozen_at"] = prosody_frozen_at
                save(full, ckpt_path)
                save({"model": model.state_dict(), "step": step,
                      "config": model.config()}, output / "model.pt")  # fmt: skip
                if step % copy_every == 0:
                    shutil.copy(ckpt_path, output / f"step_{step:06d}.pt")
                save_samples(model, sample_set, output / "samples" / f"step_{step:06d}")
                history_path.write_text(json.dumps(history))
                log_validation(step)
            if step >= steps:
                break
            ready = time.time()
    return model


def with_emotions(model: Voice) -> Voice:
    """The same model with AdaLN / FiLM emotion conditioning added (zero-init: speaks identically at step 0)."""
    new = Voice(Config(**(model.config() | {"emotion": EMOTION_SIZE, "emotion_film": True})))
    missing, unexpected = new.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(is_emotion_param(k) for k in missing), (missing, unexpected)
    return new


def load(path: Path) -> Voice:
    """Loads a saved model (.safetensors or .pt checkpoint)."""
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
    """Saves a model for publishing (.safetensors + .json config)."""
    from safetensors.torch import save_file

    path = Path(path)
    weights = {k: v.contiguous() for k, v in model.state_dict().items() if not k.startswith("to_teacher.")}
    save_file(weights, path)
    config = model.config() | {"teacher": 0}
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
    parser.add_argument("--critics-from", type=Path, help="reuse the critics of this GAN checkpoint (last.pt)")
    parser.add_argument("--emotion", action="store_true", help="learn emotions (FiLM/AdaLN + CFG)")
    parser.add_argument("--emotion-share", type=float, default=0.4, help="fraction of emotional clips per batch")
    parser.add_argument("--emotion-weight", type=float, default=1.0, help="weight of guessing the emotion from the text")
    parser.add_argument("--emotion-lr", type=float, default=1.0, help="the emotion/FiLM parts learn this many times faster")
    parser.add_argument("--decoupled-share", type=float, help="fraction of emotional draws from ambiguous paired clips")
    parser.add_argument("--freeze-encoder", action="store_true", help="lock embeddings + text encoder during emotion FT")
    parser.add_argument("--emotion-dropout", type=float, default=0.15, help="condition dropout probability for CFG")
    parser.add_argument("--prosody-weight", type=float, default=1.0, help="weight multiplier on durations/pauses/pitch/energy")
    parser.add_argument("--prosody-patience", type=int, default=0,
                        help="freeze the prosody parts at their best after this many validations without improvement")
    parser.add_argument("--freeze-prosody", action="store_true", help="the prosody parts never learn (e.g. the GAN)")
    parser.add_argument("--prosody-only-actresses", action="store_true",
                        help="the emotional clips teach only melody, loudness, pauses and speed, not the diction")
    args = parser.parse_args()
    train(args.data, args.output, args.steps, args.batch, args.learning_rate,
          sample_every=args.sample_every, sample_split=args.sample_split, gan=args.gan,
          start_from=args.start_from, predicted_prosody=args.predicted_prosody,
          adversarial_weight=args.adversarial_weight, imitation_weight=args.imitation_weight,
          sound_weight=args.sound_weight, click=args.click, teacher=args.teacher,
          teacher_weight=args.teacher_weight, melody_weight=args.melody_weight,
          workers=args.workers, emotion=args.emotion, emotion_share=args.emotion_share,
          emotion_weight=args.emotion_weight, critics_from=args.critics_from, emotion_lr=args.emotion_lr,
          decoupled_share=args.decoupled_share, freeze_text_encoder=args.freeze_encoder,
          emotion_dropout=args.emotion_dropout, prosody_weight=args.prosody_weight,
          prosody_patience=args.prosody_patience, freeze_prosody_parts=args.freeze_prosody,
          prosody_only_actresses=args.prosody_only_actresses)


if __name__ == "__main__":
    main()
