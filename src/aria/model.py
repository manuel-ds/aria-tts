"""The model: from phonemes to the synthesizer's numbers.

    phonemes ─► embedding ─► encoder (4 blocks) ─► durations ─► expansion to frames
             ─► decoder A (2 blocks) ─► pitch, voicing, energy
             ─► decoder B (5 blocks) ─► two spectral envelopes per frame ─► synthesizer ─► wave

A small FastSpeech-2-style transformer. During training it gets the REAL durations and pitch
(teacher forcing); when speaking, the ones it predicts itself.

With emotions (`emotion_film=True`), a compact zero-preserving MLP encodes the emotion vector
into a 64-dim conditioning vector that modulates DurationPredictor, Decoder A, Decoder B and
MelodyPainter via zero-initialized AdaLN / FiLM layers. At emotion=0 (neutral) every FiLM
layer is mathematically the exact identity, so neutral Aria is never disturbed. At inference
time, `intensity != 1.0` uses Classifier-Free Guidance (CFG):
    y_cfg = y_neutral + intensity * (y_emotion - y_neutral)
keeping both branches strictly inside the training distribution.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from aria.inventory import INVENTORY, SPECIAL
from aria.synth import N_CEP, synthesize, synthesize_batch
from aria.synth import jitter as pitch_jitter

SYMBOLS = ["<pad>", *SPECIAL] + [f.symbol for f in INVENTORY]
INDEX = {s: i for i, s in enumerate(SYMBOLS)}
PAUSES = {INDEX[s] for s in SPECIAL}
EMOTION_DIM = 64  # compact bottleneck for AdaLN / FiLM projections


def encode(phonemes: list[str]) -> tuple[list[int], list[int], list[int]]:
    """From ["|", "ˈa", "tː", ...] to three lists of numbers: symbol, stressed yes/no, long yes/no."""
    symbols, stresses, long_flags = [], [], []
    for f in phonemes:
        symbols.append(INDEX[f.replace("ˈ", "").replace("ː", "")])
        stresses.append(int(f.startswith("ˈ")))
        long_flags.append(int(f.endswith("ː")))
    return symbols, stresses, long_flags


@dataclass
class Config:
    width: int = 192  # how many numbers describe each phoneme / frame
    heads: int = 2  # how many attention heads in each block
    text_blocks: int = 4
    blocks_a: int = 2
    blocks_b: int = 5
    hidden: int = 384  # inner width of each block's feed-forward network
    kernel: int = 3  # the feed-forward also looks at neighbours: 3 positions at a time
    dropout: float = 0.1
    # dataset statistics, to work with "normalized" numbers (mean 0, deviation 1)
    log_f0_mean: float = math.log(150.0)
    log_f0_std: float = 0.2
    energy_mean: float = -35.0
    energy_std: float = 12.0
    # the synthesizer: how many numbers per envelope, and whether the noise is free in vowels too
    # (its envelope decides the mix with the comb) or only a fixed trickle, as at the beginning
    n_cep: int = N_CEP
    free_noise: bool = True
    click: int = 0  # numbers for the shape of the vocal-fold click (0 = minimum phase only)
    # pauses: besides the duration, for every symbol that can be a pause ("|" and punctuation)
    # the model also says WHETHER there is a pause. So it doesn't average "nothing" and "long pause".
    pause_yes_no: bool = True
    # the linguistic teacher (aria.teacher): how many numbers BERT's vector has for each word.
    # 0 = no teacher. Only used during training: the speaking model doesn't use it.
    teacher: int = 0
    # the melody painter: besides the "mean" melody, the model learns to draw one with flow
    # matching. When speaking, you choose which one to use.
    generative_melody: bool = True
    # the audio sample rate: 16 kHz for the M-AILABS voice, 24 kHz for the synthetic voice.
    # A frame is always 10 ms: only the number of samples the synthesizer plays changes.
    sr: int = 16000
    cep_mean: list[float] | None = None  # the dataset's mean envelope: [comb, noise], 2 · n_cep numbers
    # emotions (aria.emotion): number of emotion axes (4: joy, anger, sadness, fear; 0 = none).
    # emotion_film=True uses MLP + AdaLN/FiLM inside DurationPredictor, Decoder A/B and Painter,
    # plus CFG in speak(). False keeps backwards compatibility with the legacy additive PAD model.
    emotion: int = 0
    emotion_film: bool = False

    def __post_init__(self):
        """Fits cep_mean to n_cep: missing details are zero, extra ones are dropped."""
        if self.cep_mean is None:
            self.cep_mean = [math.log(0.01)] + [0.0] * (2 * self.n_cep - 1)
        meta = len(self.cep_mean) // 2
        if meta != self.n_cep:
            fit = lambda v: (list(v) + [0.0] * self.n_cep)[: self.n_cep]  # noqa: E731
            self.cep_mean = fit(self.cep_mean[:meta]) + fit(self.cep_mean[meta:])

    @classmethod
    def from_saved(cls, d: dict) -> Config:
        """Configurations saved before the newer synthesizer or FiLM emotions."""
        defaults = {"n_cep": 30, "free_noise": False, "pause_yes_no": False, "generative_melody": False, "emotion_film": False}
        return cls(**(defaults | d))


# ---------------------------------------------------------------------------------------
# The building blocks
# ---------------------------------------------------------------------------------------


class EmotionEncoder(nn.Module):
    """Bias-free MLP mapping an emotion vector [B, E] -> [B, EMOTION_DIM].
    Because both linear layers have bias=False and GELU(0)=0, neutral (all zeros) ALWAYS maps
    to exact zeros, so every downstream FiLM layer stays the exact identity for neutral speech."""

    def __init__(self, n_emotions: int, dim: int = EMOTION_DIM):
        super().__init__()
        self.fc1 = nn.Linear(n_emotions, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.fc2(F.gelu(self.fc1(e))))


class Film(nn.Module):
    """Zero-initialized Feature-wise Linear Modulation: x * (1 + scale(cond)) + shift(cond).
    Starts at exact identity (weight=0, bias=False); also exact identity whenever cond=0."""

    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * channels, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None, channel_last: bool = True) -> torch.Tensor:
        if cond is None:
            return x
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        if channel_last:  # x: [B, T, C]
            return x * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return x * (1.0 + scale[:, :, None]) + shift[:, :, None]  # x: [B, C, T]


def rope(x: torch.Tensor) -> torch.Tensor:
    """Rotary Position Embedding: rotates the vectors by an angle that depends on the position.

    This way attention knows how far apart two elements are in the sequence. x: [B, heads, T, D]
    """
    d, t = x.shape[-1], x.shape[-2]
    frequencies = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    angles = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequencies
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    """A transformer block: attention + feed-forward, with optional AdaLN (FiLM) conditioning."""

    def __init__(self, c: Config, film: bool = False):
        super().__init__()
        self.heads = c.heads
        self.norm_att = nn.LayerNorm(c.width)
        self.qkv = nn.Linear(c.width, 3 * c.width)
        self.projection = nn.Linear(c.width, c.width)
        self.norm_ff = nn.LayerNorm(c.width)
        self.ff1 = nn.Conv1d(c.width, c.hidden, c.kernel, padding=c.kernel // 2)
        self.ff2 = nn.Conv1d(c.hidden, c.width, 1)
        self.dropout = nn.Dropout(c.dropout)
        self.film_att = Film(EMOTION_DIM, c.width) if film else None
        self.film_ff = Film(EMOTION_DIM, c.width) if film else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, width] · mask: [B, T], True where there is a real element (not padding)
        b, t, d = x.shape
        x_att = self.norm_att(x)
        if self.film_att is not None:
            x_att = self.film_att(x_att, cond)
        q, k, v = self.qkv(x_att).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(
            rope(q), rope(k), v, attn_mask=mask[:, None, None, :],
            dropout_p=self.dropout.p if self.training else 0.0,
        )  # fmt: skip
        x = x + self.dropout(self.projection(att.transpose(1, 2).reshape(b, t, d)))
        x_ff = self.norm_ff(x)
        if self.film_ff is not None:
            x_ff = self.film_ff(x_ff, cond)
        h = (x_ff * mask[..., None]).transpose(1, 2)
        x = x + self.dropout(self.ff2(F.gelu(self.ff1(h))).transpose(1, 2))
        return x * mask[..., None]


class Stack(nn.Module):
    def __init__(self, c: Config, n_items: int, film: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList(Block(c, film=film) for _ in range(n_items))
        self.norm = nn.LayerNorm(c.width)

    def forward(self, x, mask, cond: torch.Tensor | None = None):
        for block in self.blocks:
            x = block(x, mask, cond)
        return self.norm(x) * mask[..., None]


class DurationPredictor(nn.Module):
    """For each phoneme: how many frames does it last? Predicts log(1 + duration), because
    durations vary a lot.

    With pause_yes_no it has a second answer for the symbols that can be pauses: is there a
    pause or not? (a "logit": positive = yes). A pause's duration is only learned when the pause
    is really there, so it isn't "watered down" by the times it is missing.
    """

    def __init__(self, c: Config):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(c.width, c.width, 3, padding=1) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(c.width) for _ in range(2))
        self.films = nn.ModuleList(Film(EMOTION_DIM, c.width) for _ in range(2)) if (c.emotion and c.emotion_film) else None
        self.output = nn.Linear(c.width, 1)
        self.pause_output = nn.Linear(c.width, 1) if c.pause_yes_no else None
        self.dropout = nn.Dropout(c.dropout)

    def _layers(self, h, cond: torch.Tensor | None = None):
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            h = norm(F.relu(layer(h.transpose(1, 2)).transpose(1, 2)))
            if self.films is not None:
                h = self.films[i](h, cond)
            h = self.dropout(h)
        return h

    def forward(self, h, mask, cond: torch.Tensor | None = None):
        return self.output(self._layers(h, cond)).squeeze(-1) * mask

    def pause(self, h, mask, cond: torch.Tensor | None = None):
        return self.pause_output(self._layers(h, cond)).squeeze(-1) * mask


class MelodyPainter(nn.Module):
    """The melody painter: draws a melody instead of predicting its mean.

    It learns the "arrows" of flow matching: given a half-finished drawing x (normalized log-pitch,
    one number per frame), the time t between 0 (noise) and 1 (melody) and the states of
    decoder A (what is being said), it says which way to move each point. Convolutions with
    growing dilation look at neighbours up to about half a second: the melody stays smooth.
    """

    def __init__(self, c: Config, channels: int = 128):
        super().__init__()
        self.input_proj = nn.Conv1d(c.width + 2, channels, 5, padding=2)
        self.film = Film(EMOTION_DIM, channels) if (c.emotion and c.emotion_film) else None
        self.layers = nn.ModuleList(nn.Conv1d(channels, channels, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8, 1))
        self.output = nn.Conv1d(channels, 1, 3, padding=1)

    def forward(self, x, t, states, cond: torch.Tensor | None = None):  # x [B, T], t [B], states [B, T, C] → arrows [B, T]
        y = torch.cat([x[:, None], t[:, None, None].expand(-1, 1, x.shape[1]), states.transpose(1, 2)], 1)
        y = F.gelu(self.input_proj(y))
        if self.film is not None:
            y = self.film(y, cond, channel_last=False)
        for layer in self.layers:
            y = y + F.gelu(layer(y))
        return self.output(y)[:, 0]


def expand(h: torch.Tensor, durations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The length regulator: repeats each phoneme's vector as many times as it has frames."""
    pieces = [torch.repeat_interleave(h[i], durations[i], dim=0) for i in range(len(h))]
    t = max(1, max(len(p) for p in pieces))
    output = h.new_zeros(len(h), t, h.shape[-1])
    mask = torch.zeros(len(h), t, dtype=torch.bool, device=h.device)
    for i, p in enumerate(pieces):
        output[i, : len(p)] = p
        mask[i, : len(p)] = True
    return output, mask


# ---------------------------------------------------------------------------------------
# The whole model
# ---------------------------------------------------------------------------------------


class Voice(nn.Module):
    def __init__(self, c: Config | None = None):
        super().__init__()
        self.c = c = c or Config()
        film = bool(c.emotion and c.emotion_film)
        self.emb_symbol = nn.Embedding(len(SYMBOLS), c.width, padding_idx=0)
        self.emb_stress = nn.Embedding(2, c.width)
        self.emb_long = nn.Embedding(2, c.width)
        self.encoder = Stack(c, c.text_blocks, film=False)
        self.durations = DurationPredictor(c)
        self.decoder_a = Stack(c, c.blocks_a, film=film)
        self.prosody_head = nn.Linear(c.width, 3)  # log-pitch, voicing, energy
        self.prosody_input = nn.Linear(3, c.width)
        self.decoder_b = Stack(c, c.blocks_b, film=film)
        self.envelope_head = nn.Linear(c.width, 2 * c.n_cep + c.click)  # comb, noise, click shape
        self.painter = MelodyPainter(c) if c.generative_melody else None
        # training only: translates a word's state into BERT's "language"
        self.to_teacher = nn.Linear(c.width, c.teacher) if c.teacher else None
        # emotions: v2 uses EmotionEncoder + AdaLN/FiLM in DurationPredictor, Decoder A/B & Painter;
        # legacy v1 (emotion_film=False) used a single additive Linear(emotion, width) post-encoder.
        self.emotion_input = self.emotion_encoder = self.emotion_head = None
        if c.emotion:
            if c.emotion_film:
                self.emotion_encoder = EmotionEncoder(c.emotion, EMOTION_DIM)
                # predicts 1 + c.emotion logits: [neutral, joy, anger, sadness, fear]
                self.emotion_head = nn.Sequential(nn.Linear(c.width, 64), nn.GELU(), nn.Linear(64, 1 + c.emotion))
            else:
                self.emotion_input = nn.Linear(c.emotion, c.width)
                nn.init.zeros_(self.emotion_input.weight)
                nn.init.zeros_(self.emotion_input.bias)
                self.emotion_head = nn.Sequential(nn.Linear(c.width, 64), nn.GELU(), nn.Linear(64, c.emotion), nn.Tanh())
        # at the start the envelopes are (almost) "the dataset's mean envelope": training starts there.
        # Tiny but non-zero weights: with exact zeros the gradient would not reach decoder B.
        nn.init.normal_(self.envelope_head.weight, std=1e-3)
        with torch.no_grad():
            self.envelope_head.bias.copy_(torch.cat([torch.tensor(c.cep_mean), torch.zeros(c.click)]))

    # --- from text to frames ----------------------------------------------------------

    def encode_emotion(self, emotion: torch.Tensor | None) -> torch.Tensor | None:
        if emotion is None or self.emotion_encoder is None:
            return None
        return self.emotion_encoder(emotion)

    def emotion_logits(self, text_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Raw logits [B, 1 + E] for v2 classification (or [B, E] for legacy v1)."""
        m = mask[..., None].to(text_states.dtype)
        return self.emotion_head((text_states * m).sum(1) / m.sum(1).clamp(min=1))

    def guess_emotion(self, text_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The emotion vector [B, E] predicted from the sentence's encoder states."""
        out = self.emotion_logits(text_states, mask)
        if self.c.emotion_film:
            return F.softmax(out, dim=-1)[:, 1:]  # probability of each non-neutral axis in [0, 1]^E
        return out

    def read(self, symbols, stresses, long_flags, emotion=None, details: bool = False):
        """The encoder reads the symbols: states [B, N, C], log-durations [B, N] and the mask.

        emotion [B, E]: the emotion to speak with. None = the one the model guesses from the text.
        details=True returns (h, log_durations, mask, text_states, guess_or_logits, cond)."""
        mask = symbols != 0
        x = self.emb_symbol(symbols) + self.emb_stress(stresses) + self.emb_long(long_flags)
        h = text = self.encoder(x, mask)
        guess = cond = None
        if self.c.emotion:
            if self.c.emotion_film:
                logits = self.emotion_logits(text, mask)
                guess = logits
                e = F.softmax(logits, dim=-1)[:, 1:] if emotion is None else emotion.to(h.dtype)
                cond = self.encode_emotion(e)
            else:
                guess = self.guess_emotion(text, mask)
                h = h + self.emotion_input(guess if emotion is None else emotion.to(h.dtype))[:, None, :]
        elif emotion is not None:
            raise ValueError("this model was trained without emotions")
        log_durations = self.durations(h, mask, cond)
        if details:
            return h, log_durations, mask, text, guess, cond
        return h, log_durations, mask

    def word_states(self, h, symbols):
        """Each word's state: the mean of the encoder states over its phonemes.
        Words are the stretches between one special symbol and the next ("|", punctuation).
        Returns [B, words, C] and which words really exist [B, words]."""
        special = torch.isin(symbols, torch.tensor(sorted(PAUSES), device=symbols.device)) | (symbols == 0)
        first_special = torch.cat([torch.ones_like(special[:, :1]), special[:, :-1]], dim=1)
        start = ~special & first_special  # the first phoneme of each word
        index = torch.where(special, -1, torch.cumsum(start.long(), dim=1) - 1)
        b, n = symbols.shape[0], int(index.max()) + 1 if (index >= 0).any() else 0
        total_sum = h.new_zeros(b, n, h.shape[-1])
        count = h.new_zeros(b, n)
        valid = index >= 0
        rows = torch.arange(b, device=h.device)[:, None].expand_as(index)
        total_sum = total_sum.index_put((rows[valid], index[valid]), h[valid], accumulate=True)
        count = count.index_put((rows[valid], index[valid]), torch.ones_like(count[0, 0]).expand(int(valid.sum())), accumulate=True)
        return total_sum / count.clamp(min=1)[..., None], count > 0

    @torch.no_grad()
    def draw_melody(
        self, a_frame, temperature: float = 1.0, steps: int = 16, seed: int = 0,
        cond: torch.Tensor | None = None, cfg_scale: float = 1.0,
    ) -> torch.Tensor:  # fmt: skip
        """The painter draws a melody (normalized log-pitch, [B, T]): it starts from noise and
        follows the arrows in small steps. If a_frame has batch 2 ([uncond, cond]) and cfg_scale != 1.0,
        applies Classifier-Free Guidance at every Euler step and returns [1, T]."""
        g = torch.Generator(device=a_frame.device).manual_seed(seed)
        guided = cond is not None and a_frame.shape[0] == 2 and cfg_scale != 1.0
        b = 1 if guided else a_frame.shape[0]
        x = torch.randn((b, a_frame.shape[1]), generator=g, device=a_frame.device) * temperature
        for k in range(steps):
            if guided:
                x_in = x.expand(2, -1)
                t = torch.full((2,), k / steps, device=a_frame.device)
                v = self.painter(x_in, t, a_frame, cond)
                arrows = v[0:1] + cfg_scale * (v[1:2] - v[0:1])
            else:
                t = torch.full((b,), k / steps, device=a_frame.device)
                arrows = self.painter(x, t, a_frame, cond)
            x = x + arrows / steps
        return x

    def pause_logit(self, h, mask, cond: torch.Tensor | None = None):
        """For each symbol: is there a pause? (positive = yes). None if the model can't tell."""
        return self.durations.pause(h, mask, cond) if self.c.pause_yes_no else None

    def predicted_durations(
        self, symbols, h, log_durations, mask, speed: float = 1.0,
        cond: torch.Tensor | None = None, pause_logit: torch.Tensor | None = None,
    ) -> torch.Tensor:  # fmt: skip
        """How many frames each symbol lasts when the model speaks on its own.
        Every sound lasts at least one frame; a pause lasts as predicted if the model says it
        is there (at least one frame), otherwise it disappears."""
        durations = (torch.expm1(log_durations) / speed).round().clamp(min=0).long()
        pause = torch.isin(symbols, torch.tensor(sorted(PAUSES), device=symbols.device))
        durations = torch.where(~pause & (durations < 1), torch.ones_like(durations), durations)
        if self.c.pause_yes_no:
            logit = self.pause_logit(h, mask, cond) if pause_logit is None else pause_logit
            present = logit > 0
            durations = torch.where(pause & ~present, torch.zeros_like(durations), durations)
            durations = torch.where(pause & present & (durations < 1), torch.ones_like(durations), durations)
        return durations * mask

    def prosody(self, h_frame, frame_mask, cond: torch.Tensor | None = None):
        a = self.decoder_a(h_frame, frame_mask, cond)
        return a, self.prosody_head(a)  # [B, T, 3]: normalized log-pitch, voicing logit, normalized energy

    def envelopes(self, a, prosody_true_or_predicted, frame_mask, cond: torch.Tensor | None = None):
        """prosody: [B, T, 3] with normalized log-pitch, voicing (0/1), normalized energy.
        Returns (comb envelope, noise envelope, click shape or None)."""
        b = self.decoder_b(a + self.prosody_input(prosody_true_or_predicted), frame_mask, cond)
        output = self.envelope_head(b)
        n = self.c.n_cep
        click = output[..., 2 * n :] if self.c.click else None
        return output[..., :n], output[..., n : 2 * n], click

    def render_batch(self, f0, voiced, cep_a, cep_r, click=None, **options) -> torch.Tensor:
        """Like `render`, but for many sentences at once ([B, T] → [B, samples]): for training."""
        return synthesize_batch(f0, voiced, cep_a, cep_r, free_noise=self.c.free_noise, click=click,
                                sr=self.c.sr, **options)  # fmt: skip

    def render(self, f0, voiced, cep_a, cep_r, click=None, **options) -> torch.Tensor:
        """The synthesizer, with this model's rules (free noise or not, click)."""
        return synthesize(f0, voiced, cep_a, cep_r, free_noise=self.c.free_noise, click=click, sr=self.c.sr,
                          **options)  # fmt: skip

    # --- normalization -------------------------------------------------------------------

    def normalize(self, f0, voiced, energy):
        c = self.c
        return torch.stack([
            (torch.log(f0.clamp(min=40)) - c.log_f0_mean) / c.log_f0_std,
            voiced.float(),
            (energy - c.energy_mean) / c.energy_std,
        ], dim=-1)  # fmt: skip

    def denormalize_f0(self, x):
        return torch.exp(x * self.c.log_f0_std + self.c.log_f0_mean)

    # --- use: from text to audio ----------------------------------------------------------

    @torch.no_grad()
    def speak(
        self, phonemes: list[str], speed: float = 1.0, pitch: float = 1.0, min_phase: bool = True,
        melody: str = "mean", temperature: float = 1.0, seed: int = 0, jitter: float = 0.0,
        tail: float = 0.0, emotion=None, intensity: float = 1.0,
    ) -> torch.Tensor:  # fmt: skip
        """Generates the audio of a phoneme sequence, using only what the model predicts.
        With FiLM emotions (`emotion_film=True`), `intensity` acts as Classifier-Free Guidance (CFG):
        y_cfg = y_neutral + intensity * (y_emotion - y_neutral), keeping both branches strictly
        inside the training distribution (0 = neutral, 1 = as learned, 1.5 = stronger)."""
        self.eval()
        device = next(self.parameters()).device
        s, a, l = (torch.tensor([v], device=device) for v in encode(phonemes))

        if not self.c.emotion and emotion is not None:
            raise ValueError("this model was trained without emotions")

        if self.c.emotion and self.c.emotion_film:
            e_vec = self.emotion_of(phonemes) if emotion is None else emotion
            e = torch.tensor([e_vec], dtype=torch.float32, device=device)
            use_cfg = intensity != 1.0 and intensity != 0.0 and e.abs().max().item() > 0.0
            if intensity == 0.0:
                e = torch.zeros_like(e)
            if use_cfg:
                # Batch of 2: [0] = neutral/uncond, [1] = target emotion
                e_pair = torch.cat([torch.zeros_like(e), e], dim=0)
                mask = s != 0
                text = self.encoder(self.emb_symbol(s) + self.emb_stress(a) + self.emb_long(l), mask)
                h_pair = text.expand(2, -1, -1)
                mask_pair = mask.expand(2, -1)
                cond = self.encode_emotion(e_pair)
                log_d_pair = self.durations(h_pair, mask_pair, cond)
                log_durations = log_d_pair[0:1] + intensity * (log_d_pair[1:2] - log_d_pair[0:1])
                p_logit = None
                if self.c.pause_yes_no:
                    p_pair = self.pause_logit(h_pair, mask_pair, cond)
                    p_logit = p_pair[0:1] + intensity * (p_pair[1:2] - p_pair[0:1])
                durations = self.predicted_durations(s, text, log_durations, mask, speed, pause_logit=p_logit)
                h_frame, frame_mask = expand(text, durations)
                h_frame_pair, fmask_pair = h_frame.expand(2, -1, -1), frame_mask.expand(2, -1)
                a_pair, pros_pair = self.prosody(h_frame_pair, fmask_pair, cond)
                pros_cfg = pros_pair[0:1] + intensity * (pros_pair[1:2] - pros_pair[0:1])
                voiced = (pros_cfg[..., 1] > 0).float()
                log_f0 = pros_cfg[..., 0]
                if melody == "painter":
                    if self.painter is None:
                        raise ValueError('this model has no melody painter: use melody="mean"')
                    log_f0 = self.draw_melody(a_pair, temperature=temperature, seed=seed, cond=cond, cfg_scale=intensity)
                elif melody != "mean":
                    raise ValueError(f'unknown melody: {melody!r} ("mean" or "painter")')
                predicted = torch.stack([log_f0, voiced, pros_cfg[..., 2]], dim=-1).expand(2, -1, -1)
                cep_a_p, cep_r_p, click_p = self.envelopes(a_pair, predicted, fmask_pair, cond)
                cep_a = cep_a_p[0:1] + intensity * (cep_a_p[1:2] - cep_a_p[0:1])
                cep_r = cep_r_p[0:1] + intensity * (cep_r_p[1:2] - cep_r_p[0:1])
                click = None if click_p is None else (click_p[0:1] + intensity * (click_p[1:2] - click_p[0:1]))
            else:
                h, log_durations, mask, _, _, cond = self.read(s, a, l, emotion=e, details=True)
                durations = self.predicted_durations(s, h, log_durations, mask, speed, cond=cond)
                h_frame, frame_mask = expand(h, durations)
                a_frame, pros = self.prosody(h_frame, frame_mask, cond)
                voiced = (pros[..., 1] > 0).float()
                log_f0 = pros[..., 0]
                if melody == "painter":
                    if self.painter is None:
                        raise ValueError('this model has no melody painter: use melody="mean"')
                    log_f0 = self.draw_melody(a_frame, temperature=temperature, seed=seed, cond=cond)
                elif melody != "mean":
                    raise ValueError(f'unknown melody: {melody!r} ("mean" or "painter")')
                predicted = torch.stack([log_f0, voiced, pros[..., 2]], dim=-1)
                cep_a, cep_r, click = self.envelopes(a_frame, predicted, frame_mask, cond)
        else:
            # Base model (no emotions) or legacy additive emotion model
            e_in = None
            if self.c.emotion and (emotion is not None or intensity != 1.0):
                e_vec = self.emotion_of(phonemes) if emotion is None else emotion
                e_in = torch.tensor([e_vec], dtype=torch.float32, device=device) * intensity
            h, log_durations, mask = self.read(s, a, l, emotion=e_in)
            durations = self.predicted_durations(s, h, log_durations, mask, speed)
            h_frame, frame_mask = expand(h, durations)
            a_frame, pros = self.prosody(h_frame, frame_mask)
            voiced = (pros[..., 1] > 0).float()
            log_f0 = pros[..., 0]
            if melody == "painter":
                if self.painter is None:
                    raise ValueError('this model has no melody painter: use melody="mean"')
                log_f0 = self.draw_melody(a_frame, temperature=temperature, seed=seed)
            elif melody != "mean":
                raise ValueError(f'unknown melody: {melody!r} ("mean" or "painter")')
            predicted = torch.stack([log_f0, voiced, pros[..., 2]], dim=-1)
            cep_a, cep_r, click = self.envelopes(a_frame, predicted, frame_mask)

        f0 = self.denormalize_f0(log_f0[0]) * pitch * pitch_jitter(log_f0.shape[1], jitter, seed).to(log_f0.device)
        f0, voiced, cep_a, cep_r = f0.cpu(), voiced[0].cpu(), cep_a[0].cpu(), cep_r[0].cpu()
        click = None if click is None else click[0].cpu()
        if tail > 0 and s[0, -1].item() in PAUSES:  # the sentence ends with a pause: let the voice fade there
            end = last_sound(voiced, cep_a, cep_r, int(durations[0, :-1].sum())) + 1
            f0, voiced, cep_a, cep_r, click = add_tail(f0, voiced, cep_a, cep_r, click, end, round(tail * 100))
        return self.render(f0, voiced, cep_a, cep_r, click, min_phase=min_phase)

    @torch.no_grad()
    def emotion_of(self, phonemes: list[str]) -> tuple[float, ...] | None:
        """The emotion vector the model reads in a sentence (None for a model without emotions)."""
        if not self.c.emotion:
            return None
        self.eval()
        device = next(self.parameters()).device
        s, a, l = (torch.tensor([v], device=device) for v in encode(phonemes))
        mask = s != 0
        text = self.encoder(self.emb_symbol(s) + self.emb_stress(a) + self.emb_long(l), mask)
        guess = self.guess_emotion(text, mask)
        return tuple(round(float(v), 3) for v in guess[0])

    def config(self) -> dict:
        return asdict(self.c)


def is_emotion_param(name: str) -> bool:
    """True for parameters belonging exclusively to emotion conditioning / classification."""
    return name.startswith("emotion_") or ".film" in name


def last_sound(voiced, cep_a, cep_r, end: int, back: int = 12, margin_db: float = 30.0) -> int:
    """The last frame that really sounds, before frame `end` (where the final pause starts)."""
    start = max(end - back, 0)
    volume = torch.maximum(torch.where(voiced[start:end] > 0, cep_a[start:end, 0], -torch.inf), cep_r[start:end, 0])
    loud = torch.nonzero(volume >= volume.max() - margin_db / 20 * math.log(10))
    return start + int(loud[-1]) if len(loud) else end - 1


def add_tail(f0, voiced, cep_a, cep_r, click, end: int, frame: int, db: float = 40.0):
    """The last sound fading out gently, instead of stopping."""
    last = end - 1
    missing = end + frame - len(f0)
    if missing > 0:  # the final pause is too short: lengthen everything
        f0, voiced, cep_a, cep_r = (torch.cat([v, v[-1:].expand(missing, *v.shape[1:])]) for v in (f0, voiced, cep_a, cep_r))
        click = None if click is None else torch.cat([click, click[-1:].expand(missing, *click.shape[1:])])
    f0, voiced, cep_a, cep_r = (v.clone() for v in (f0, voiced, cep_a, cep_r))
    drop = torch.arange(1, frame + 1, dtype=cep_a.dtype) / frame * db / 20 * math.log(10)  # in natural units of c0
    tail = slice(end, end + frame)
    f0[tail], voiced[tail] = f0[last], voiced[last]
    cep_a[tail], cep_r[tail] = cep_a[last], cep_r[last]
    cep_a[tail, 0] -= drop
    cep_r[tail, 0] -= drop
    if click is not None:
        click = click.clone()
        click[tail] = click[last]
    return f0, voiced, cep_a, cep_r, click


def count_parameters(model: nn.Module) -> dict[str, int]:
    parts = {
        "embedding": [model.emb_symbol, model.emb_stress, model.emb_long],
        "text encoder": [model.encoder],
        "duration predictor": [model.durations],
        "decoder A + prosody": [model.decoder_a, model.prosody_head],
        "decoder B + envelopes": [model.prosody_input, model.decoder_b, model.envelope_head],
    }
    if getattr(model, "painter", None) is not None:
        parts["melody painter"] = [model.painter]
    if getattr(model, "emotion_encoder", None) is not None:
        parts["emotions (encoder + head)"] = [model.emotion_encoder, model.emotion_head]
    elif getattr(model, "emotion_input", None) is not None:
        parts["emotions (legacy)"] = [model.emotion_input, model.emotion_head]
    counts = {name: sum(p.numel() for m in modules for p in m.parameters()) for name, modules in parts.items()}
    counts["total"] = sum(counts.values())
    if getattr(model, "to_teacher", None) is not None:  # not counted: thrown away after training
        counts["training only: to the teacher"] = sum(p.numel() for p in model.to_teacher.parameters())
    return counts
