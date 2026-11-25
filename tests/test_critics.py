import torch

from aria.train import losses
from aria.critics import Critics
from aria.model import Voice
from tests.test_model import fake_batch


def test_each_critic_gives_a_vote_and_its_inner_reactions():
    critics = Critics()
    audio = 0.1 * torch.randn(2, 8000)
    for critic in critics.members:
        vote, activations = critic(audio)
        assert vote.shape[0] == 2 and len(activations) >= 5


def test_the_critics_are_small():
    assert sum(p.numel() for p in Critics().parameters()) < 1_500_000


def test_a_gan_step_trains_both_the_critics_and_the_model():
    model, critics = Voice(), Critics()
    segments = []
    losses(model, fake_batch(), "cpu", segment=30, segments=segments)
    n = min(len(f) for f, _ in segments)
    fakes = torch.stack([f[:n] for f, _ in segments])
    reals = torch.stack([v[:n] for _, v in segments])

    # the critics get the gradient, the model doesn't (detach)
    critics.critics_loss(reals, fakes).backward()
    assert all(p.grad is not None for p in critics.parameters())
    assert all(p.grad is None for p in model.decoder_b.parameters())

    # the model gets the gradient from the adversarial and imitation losses
    critics.requires_grad_(False)
    adversarial, imitation = critics.generator_losses(reals, fakes)
    (adversarial + imitation).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.decoder_b.parameters())


def test_predicted_melody():
    p = losses(Voice(), fake_batch(), "cpu", segment=30, predicted_prosody=1.0)
    assert torch.isfinite(p["total"])
