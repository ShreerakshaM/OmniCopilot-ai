"""Communication policy networks.

``CandidateScorer`` replaces a flat MLP over the whole observation with a permutation-
equivariant (DeepSets-style) scorer: every candidate detection is scored by the SAME small
network from its own features, the global channel/budget features, and a pooled summary of
the other valid candidates. Why this matters for PPO:

- The environment's candidates have no meaningful order (slot 3 is not "more important"
  than slot 40). A flat MLP must learn the same rule separately for each of 60 slots.
- Shared weights cut the learning problem to one per-candidate rule plus its context.
- Padding slots are masked, so they cannot leak signal.

``CandidateActorCriticPolicy`` plugs the scorer into stable-baselines3 PPO. The actor's
latent IS the per-slot action mean (the action head is an identity), so the policy stays
equivariant end to end.

Observation layout (see ``CommunicationEnv``): ``n_slots * n_feats`` per-candidate features
(slot-major, feature 0 = detector confidence, zero for padding), then ``n_glob`` global
features.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

PAD_ACTION = -5.0  # Padding slots are always "do not transmit".


def split_observation(
    obs: torch.Tensor, n_slots: int, n_feats: int, n_glob: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a flat observation into (candidates, globals, valid_mask).

    Returns:
        cand: (B, n_slots, n_feats); glob: (B, n_glob); valid: (B, n_slots) bool, true where
        the slot holds a real candidate (confidence > 0).
    """
    expected = n_slots * n_feats + n_glob
    if obs.shape[-1] != expected:
        msg = f"observation has {obs.shape[-1]} features, expected {expected}"
        raise ValueError(msg)
    flat = obs.reshape(-1, expected)
    cand = flat[:, : n_slots * n_feats].reshape(-1, n_slots, n_feats)
    glob = flat[:, n_slots * n_feats :]
    valid = cand[..., 0] > 0.0
    return cand, glob, valid


def _masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of x (B, N, H) over valid slots (B, N); zeros when a row has none."""
    m = valid.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class CandidateScorer(nn.Module):
    """Shared per-candidate scorer with pooled set context (see module docstring)."""

    def __init__(self, n_slots: int, n_feats: int, n_glob: int, hidden: int = 64) -> None:
        super().__init__()
        self.n_slots, self.n_feats, self.n_glob, self.hidden = n_slots, n_feats, n_glob, hidden
        self.phi = nn.Sequential(
            nn.Linear(n_feats + n_glob, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden + n_glob, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        # Small last layer: a fresh policy sits near "send about half", like the flat MLP.
        nn.init.orthogonal_(self.rho[-1].weight, gain=0.01)
        nn.init.zeros_(self.rho[-1].bias)

    def encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (per-slot hidden h, pooled context, globals, valid mask)."""
        cand, glob, valid = split_observation(obs, self.n_slots, self.n_feats, self.n_glob)
        g = glob.unsqueeze(1).expand(-1, self.n_slots, -1)
        h = self.phi(torch.cat([cand, g], dim=-1))
        return h, _masked_mean(h, valid), glob, valid

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Per-slot transmit logits, shape (B, n_slots). Padding slots get PAD_ACTION."""
        h, ctx, glob, valid = self.encode(obs)
        ctx_e = ctx.unsqueeze(1).expand(-1, self.n_slots, -1)
        g_e = glob.unsqueeze(1).expand(-1, self.n_slots, -1)
        score = self.rho(torch.cat([h, ctx_e, g_e], dim=-1)).squeeze(-1)
        return torch.where(valid, score, torch.full_like(score, PAD_ACTION))


class CandidateExtractor(nn.Module):
    """SB3 ``mlp_extractor``: actor latent = per-slot scores, critic latent = pooled state."""

    def __init__(self, n_slots: int, n_feats: int, n_glob: int, hidden: int = 64) -> None:
        super().__init__()
        self.scorer = CandidateScorer(n_slots, n_feats, n_glob, hidden)
        self.value_head = nn.Sequential(
            nn.Linear(hidden + n_glob + 1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        # SB3 reads these to size the action and value heads.
        self.latent_dim_pi = n_slots
        self.latent_dim_vf = hidden

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.scorer(features)

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        _, ctx, glob, valid = self.scorer.encode(features)
        frac_valid = valid.to(ctx.dtype).mean(dim=1, keepdim=True)
        return self.value_head(torch.cat([ctx, glob, frac_valid], dim=-1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)


def make_candidate_policy_class() -> type:
    """Build the SB3 policy class lazily so importing this module never requires SB3."""
    from stable_baselines3.common.policies import ActorCriticPolicy  # noqa: PLC0415

    class CandidateActorCriticPolicy(ActorCriticPolicy):  # type: ignore[misc]
        """ActorCriticPolicy whose actor is a ``CandidateScorer`` (identity action head)."""

        def __init__(self, *args: Any, n_slots: int, n_feats: int, n_glob: int,
                     hidden: int = 64, **kwargs: Any) -> None:
            # Must be set before super().__init__, which calls _build_mlp_extractor.
            self._n_slots, self._n_feats, self._n_glob, self._hidden = n_slots, n_feats, n_glob, hidden
            super().__init__(*args, **kwargs)

        def _build_mlp_extractor(self) -> None:
            self.mlp_extractor = CandidateExtractor(
                self._n_slots, self._n_feats, self._n_glob, self._hidden)

        def _build(self, lr_schedule: Any) -> None:
            super()._build(lr_schedule)
            # SB3's orthogonal init (gain sqrt(2)) just overwrote the scorer's small last
            # layer; restore it so a fresh policy starts near "send about half".
            last = self.mlp_extractor.scorer.rho[-1]
            nn.init.orthogonal_(last.weight, gain=0.01)
            nn.init.zeros_(last.bias)
            # The extractor already outputs per-slot action means; a Linear head would mix
            # slots and destroy equivariance.
            self.action_net = nn.Identity()
            # Rebuild the optimizer so it no longer tracks the discarded Linear head.
            self.optimizer = self.optimizer_class(
                self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

        def _get_constructor_parameters(self) -> dict[str, Any]:
            data = super()._get_constructor_parameters()
            data.update(n_slots=self._n_slots, n_feats=self._n_feats,
                        n_glob=self._n_glob, hidden=self._hidden)
            return data

    return CandidateActorCriticPolicy
