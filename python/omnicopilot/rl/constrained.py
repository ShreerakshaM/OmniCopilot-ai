"""Constrained RL for the communication policy: maximize accuracy s.t. a bandwidth target.

The environment's reward is ``delta_mAP - lambda * fraction_sent``. A fixed lambda gives a
policy at whatever bandwidth that lambda happens to induce, so policies trained with
different lambdas cannot be compared at equal bandwidth. Here lambda is a Lagrange
multiplier updated by dual ascent so the policy converges to a CHOSEN bandwidth fraction:

    lambda <- clip(lambda + lr * (measured_fraction - target), 0, max_lambda)

Sending too much raises lambda (sending gets costlier); sending too little lowers it. Run
at several targets to trace a learned accuracy-vs-bandwidth curve and compare it with the
hand-designed prioritizer and random selection AT THE SAME bandwidth.
"""

from __future__ import annotations

from typing import Any


class DualAscent:
    """Projected dual-ascent update for a single ``E[fraction] <= target`` constraint."""

    def __init__(self, target: float, lam0: float = 0.05, lr: float = 0.05,
                 max_lambda: float = 10.0, ema: float = 0.0) -> None:
        """Create the multiplier.

        Args:
            target: bandwidth fraction to hold, in (0, 1].
            lam0: initial lambda (>= 0).
            lr: dual step size (> 0).
            max_lambda: upper clip (> 0), guards against runaway when infeasible.
            ema: smoothing of the measured fraction in [0, 1); 0 uses each measurement as is.
        """
        if not 0.0 < target <= 1.0:
            msg = "target must be in (0, 1]"
            raise ValueError(msg)
        if lam0 < 0.0 or lr <= 0.0 or max_lambda <= 0.0 or not 0.0 <= ema < 1.0:
            msg = "need lam0 >= 0, lr > 0, max_lambda > 0, 0 <= ema < 1"
            raise ValueError(msg)
        self.target = target
        self.lam = min(lam0, max_lambda)
        self.lr = lr
        self.max_lambda = max_lambda
        self.ema = ema
        self.smoothed: float | None = None
        self.history: list[tuple[float, float]] = []  # (measured fraction, lambda after)

    def update(self, measured_fraction: float) -> float:
        """Apply one dual step; returns the new lambda."""
        if not 0.0 <= measured_fraction <= 1.0:
            msg = "measured_fraction must be in [0, 1]"
            raise ValueError(msg)
        if self.smoothed is None or self.ema == 0.0:
            self.smoothed = measured_fraction
        else:
            self.smoothed = self.ema * self.smoothed + (1.0 - self.ema) * measured_fraction
        self.lam = min(max(self.lam + self.lr * (self.smoothed - self.target), 0.0),
                       self.max_lambda)
        self.history.append((measured_fraction, self.lam))
        return self.lam

    def satisfied(self, tolerance: float = 0.05) -> bool:
        """True if the last smoothed fraction is within `tolerance` above the target."""
        return self.smoothed is not None and self.smoothed <= self.target + tolerance


def make_lagrangian_callback(dual: DualAscent) -> Any:
    """SB3 callback applying `dual` after every rollout (built lazily; needs SB3)."""
    from stable_baselines3.common.callbacks import BaseCallback  # noqa: PLC0415

    class LagrangianCallback(BaseCallback):  # type: ignore[misc]
        """Measures the fraction of candidates sent per rollout and updates lambda."""

        def __init__(self) -> None:
            super().__init__()
            self.dual = dual
            self._sent = 0
            self._cands = 0

        def _on_training_start(self) -> None:
            self.training_env.env_method("set_bandwidth_lambda", self.dual.lam)

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                self._sent += int(info.get("n_transmitted", 0))
                self._cands += int(info.get("n_candidates", 0))
            return True

        def _on_rollout_end(self) -> None:
            if self._cands > 0:
                lam = self.dual.update(min(1.0, self._sent / self._cands))
                self.training_env.env_method("set_bandwidth_lambda", lam)
                self.logger.record("constraint/lambda", lam)
                self.logger.record("constraint/fraction_sent", self.dual.history[-1][0])
            self._sent = self._cands = 0

    return LagrangianCallback()
