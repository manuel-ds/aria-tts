"""The critics of the GAN phase (discriminators).

Two families of networks that learn to tell REAL audio from GENERATED audio:

  - period critics      look at the wave folded every p samples (p = 2, 3, 5, 7, 11):
                        if something repeats in the sound, like the comb of the voice,
                        the folded image shows regular stripes;
  - resolution critics  look at the spectrogram at three different resolutions:
                        the grain of the noise, the sharpness of the comb's lines.

The model (the "forger") learns to fool them. They are only needed during training:
the final model does not use them and does not carry them around.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from aria.audio import scale

PERIODS = (2, 3, 5, 7, 11)
RESOLUTIONS = ((256, 64), (512, 128), (1024, 256))  # at 16 kHz; at 24 kHz they get longer (same ms)


class PeriodCritic(nn.Module):
    """Folds the wave into an image with `period` columns and looks at it with 2D convolutions."""

    def __init__(self, period: int, channels=(16, 32, 64, 128, 128)):
        super().__init__()
        self.period = period
        layers, inputs = [], 1
        for i, c in enumerate(channels):
            step = 1 if i == len(channels) - 1 else 3
            layers.append(weight_norm(nn.Conv2d(inputs, c, (5, 1), (step, 1), padding=(2, 0))))
            inputs = c
        self.layers = nn.ModuleList(layers)
        self.output = weight_norm(nn.Conv2d(inputs, 1, (3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b, n = x.shape
        if n % self.period:
            x = F.pad(x, (0, self.period - n % self.period), mode="reflect")
        h = x.view(b, 1, -1, self.period)  # the "folded" wave: rows of `period` samples
        activations = []
        for layer in self.layers:
            h = F.leaky_relu(layer(h), 0.1)
            activations.append(h)
        h = self.output(h)
        activations.append(h)
        return h.flatten(1), activations


class ResolutionCritic(nn.Module):
    """Looks at the log spectrogram at one resolution."""

    def __init__(self, n_fft: int, step: int, channels: int = 32):
        super().__init__()
        self.n_fft, self.step = n_fft, step
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
            *[weight_norm(nn.Conv2d(channels, channels, (3, 9), (1, 2), padding=(1, 4))) for _ in range(3)],
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
        ])  # fmt: skip
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        window = torch.hann_window(self.n_fft, device=x.device)
        spectrum = torch.stft(x, self.n_fft, self.step, window=window, return_complex=True).abs()
        h = torch.log(spectrum + 1e-5)[:, None]  # [B, 1, frequencies, time]
        activations = []
        for layer in self.layers:
            h = F.leaky_relu(layer(h), 0.1)
            activations.append(h)
        h = self.output(h)
        activations.append(h)
        return h.flatten(1), activations


class Critics(nn.Module):
    def __init__(self, sr: int = 16000):
        super().__init__()
        self.members = nn.ModuleList(
            [PeriodCritic(p) for p in PERIODS]
            + [ResolutionCritic(scale(n, sr), scale(s, sr)) for n, s in RESOLUTIONS]
        )

    def critics_loss(self, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        """The ideal vote is 1 for real audio and 0 for generated audio (squared error)."""
        total = 0.0
        for critic in self.members:
            real_vote, _ = critic(real)
            fake_vote, _ = critic(fake.detach())  # detach: here we train the critics only
            total = total + torch.mean((real_vote - 1) ** 2) + torch.mean(fake_vote**2)
        return total

    def generator_losses(self, real: torch.Tensor, fake: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Two losses for the model:
        - adversarial: it wants the critics to give 1 (that is, "real") to the generated audio;
        - imitation (feature matching): it wants the generated audio to cause the same reactions
          as real audio INSIDE the critics too, layer by layer."""
        adversarial, imitation = 0.0, 0.0
        for critic in self.members:
            fake_vote, activations_fake = critic(fake)
            with torch.no_grad():
                _, activations_real = critic(real)
            adversarial = adversarial + torch.mean((fake_vote - 1) ** 2)
            imitation = imitation + sum(torch.mean(torch.abs(v - f)) for v, f in zip(activations_real, activations_fake))
        return adversarial, imitation
