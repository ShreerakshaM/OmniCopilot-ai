"""Tests for the per-candidate (permutation-equivariant) communication policy."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from omnicopilot.rl.policy import (  # noqa: E402
    PAD_ACTION,
    CandidateExtractor,
    CandidateScorer,
    split_observation,
)

N, F, G = 6, 7, 4


def _obs(batch: int = 3, n_valid: int = 4, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    cand = torch.rand(batch, N, F, generator=g) + 0.1  # confidence > 0 everywhere
    cand[:, n_valid:, :] = 0.0  # padding
    glob = torch.rand(batch, G, generator=g)
    return torch.cat([cand.reshape(batch, -1), glob], dim=1)


def test_split_observation_shapes_and_valid_mask() -> None:
    cand, glob, valid = split_observation(_obs(), N, F, G)
    assert cand.shape == (3, N, F)
    assert glob.shape == (3, G)
    assert valid.sum(dim=1).tolist() == [4, 4, 4]
    assert valid[:, :4].all() and not valid[:, 4:].any()


def test_split_observation_rejects_wrong_size() -> None:
    with pytest.raises(ValueError, match="expected"):
        split_observation(torch.zeros(2, 10), N, F, G)


def test_scorer_output_shape_and_padding_is_masked() -> None:
    out = CandidateScorer(N, F, G)(_obs())
    assert out.shape == (3, N)
    assert (out[:, 4:] == PAD_ACTION).all()
    assert (out[:, :4] != PAD_ACTION).all()


def test_fresh_scorer_scores_are_near_zero() -> None:
    # Small last layer: a fresh policy must not start saturated "send all"/"send none".
    out = CandidateScorer(N, F, G)(_obs())[:, :4]
    assert out.abs().max() < 0.5


def test_scorer_is_permutation_equivariant() -> None:
    torch.manual_seed(0)
    net = CandidateScorer(N, F, G)
    obs = _obs(batch=2, n_valid=5)
    perm = torch.tensor([3, 0, 4, 1, 2, 5])  # Keeps padding slot (5) last; permutes valid ones.
    cand = obs[:, : N * F].reshape(2, N, F)
    permuted = torch.cat([cand[:, perm].reshape(2, -1), obs[:, N * F :]], dim=1)
    a = net(obs)
    b = net(permuted)
    assert torch.allclose(a[:, perm], b, atol=1e-5)


def test_scorer_depends_on_each_candidates_own_features() -> None:
    torch.manual_seed(1)
    net = CandidateScorer(N, F, G)
    obs = _obs(batch=1, n_valid=4)
    base = net(obs)
    changed = obs.clone()
    changed[0, 2 * F + 1] += 1.0  # Perturb slot 2's feature 1.
    out = net(changed)
    assert not torch.allclose(out[0, 2], base[0, 2])


def test_scorer_uses_global_features() -> None:
    torch.manual_seed(2)
    net = CandidateScorer(N, F, G)
    obs = _obs(batch=1)
    changed = obs.clone()
    changed[0, -1] += 3.0
    assert not torch.allclose(net(obs)[0, :4], net(changed)[0, :4])


def test_extractor_dims_and_shapes() -> None:
    ext = CandidateExtractor(N, F, G, hidden=16)
    assert ext.latent_dim_pi == N
    assert ext.latent_dim_vf == 16
    pi, vf = ext(_obs())
    assert pi.shape == (3, N)
    assert vf.shape == (3, 16)


def test_critic_is_permutation_invariant() -> None:
    torch.manual_seed(3)
    ext = CandidateExtractor(N, F, G, hidden=16)
    obs = _obs(batch=2, n_valid=5)
    perm = torch.tensor([4, 2, 0, 3, 1, 5])
    cand = obs[:, : N * F].reshape(2, N, F)
    permuted = torch.cat([cand[:, perm].reshape(2, -1), obs[:, N * F :]], dim=1)
    assert torch.allclose(ext.forward_critic(obs), ext.forward_critic(permuted), atol=1e-5)


def test_all_padding_row_is_finite() -> None:
    obs = _obs(batch=2, n_valid=0)
    ext = CandidateExtractor(N, F, G, hidden=16)
    pi, vf = ext(obs)
    assert torch.isfinite(pi).all() and torch.isfinite(vf).all()
    assert (pi == PAD_ACTION).all()


def test_gradients_flow_to_all_parameters() -> None:
    ext = CandidateExtractor(N, F, G, hidden=16)
    pi, vf = ext(_obs())
    (pi[:, :4].sum() + vf.sum()).backward()
    missing = [n for n, p in ext.named_parameters() if p.grad is None]
    assert not missing, missing


def test_parameter_count_does_not_scale_with_slots() -> None:
    small = sum(p.numel() for p in CandidateScorer(6, F, G).parameters())
    large = sum(p.numel() for p in CandidateScorer(60, F, G).parameters())
    assert small == large  # Shared weights: independent of the number of slots.
