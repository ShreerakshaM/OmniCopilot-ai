"""Delivery models for the communication environment: idealized vs. realistic V2X.

The RL environment decides WHICH detections the ego transmits. A delivery model decides
which of those actually ARRIVE. Two models share one interface:

- ``IdealDelivery``: every transmitted detection arrives (the idealized channel most
  published cooperative-perception work assumes).
- ``V2XDelivery``: arrival depends on the sender-receiver distance (path loss), the number
  of contending stations (CSMA/CA collisions), the offered load, message fragmentation and
  a staleness deadline. It wraps the C++ ``V2XLinkModel`` (any object with a compatible
  ``evaluate`` / ``frame_error_rate`` / ``collision_probability`` / ``channel_busy_ratio``
  works, which keeps this module testable without the compiled extension).

Training on ``IdealDelivery`` and evaluating on ``V2XDelivery`` is the transfer experiment
at the heart of the project's novelty claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class ChannelObservation:
    """What the policy can observe about the channel (all in [0, 1])."""

    link_quality: float  # 1 - frame error rate at the current distance.
    collision_prob: float  # MAC collision probability.
    busy_ratio: float  # Channel busy ratio from the other stations' load.


@dataclass(frozen=True)
class DeliveryResult:
    """Outcome of one transmission attempt."""

    delivered: list[bool]  # One flag per transmitted detection (input order).
    n_fragments: int
    loss_rate: float  # Message-level loss probability the model assigned.
    latency_ms: float
    stale: bool  # True if the whole message missed the deadline.


class DeliveryModel(Protocol):
    """Interface the environment uses."""

    def observe(self, distance_m: float, n_agents: int, other_bytes: int) -> ChannelObservation:
        """Channel state visible BEFORE transmitting."""

    def deliver(
        self,
        n_detections: int,
        distance_m: float,
        n_agents: int,
        own_bytes: int,
        other_bytes: int,
        rng: np.random.Generator,
    ) -> DeliveryResult:
        """Simulate transmitting `n_detections`; say which arrive."""


class IdealDelivery:
    """Lossless, instantaneous delivery (the idealized-channel assumption)."""

    def observe(self, distance_m: float, n_agents: int, other_bytes: int) -> ChannelObservation:
        return ChannelObservation(link_quality=1.0, collision_prob=0.0, busy_ratio=0.0)

    def deliver(
        self,
        n_detections: int,
        distance_m: float,
        n_agents: int,
        own_bytes: int,
        other_bytes: int,
        rng: np.random.Generator,
    ) -> DeliveryResult:
        return DeliveryResult([True] * n_detections, 1, 0.0, 0.0, False)


class LinkModel(Protocol):
    """The subset of the C++ V2XLinkModel this module needs."""

    def evaluate(self, distance_m: float, num_contenders: int, offered_load_bps: float,
                 message_bytes: int) -> Any: ...
    def frame_error_rate(self, distance_m: float) -> float: ...
    def collision_probability(self, num_contenders: int, duty: float) -> float: ...
    def channel_busy_ratio(self, offered_load_bps: float) -> float: ...


class V2XDelivery:
    """Distance-, density- and load-dependent delivery on top of a V2X link model."""

    def __init__(
        self,
        link_model: LinkModel,
        obs_bytes: int = 256,
        mtu_bytes: int = 1200,
        step_duration_s: float = 0.5,
        deadline_ms: float | None = None,
        background_vehicles: int = 0,
        background_load_bps: float = 300e3,
    ) -> None:
        """Create the model.

        Args:
            link_model: V2X link model (C++ binding or a compatible fake).
            obs_bytes: Serialized size of one detection.
            mtu_bytes: Frame payload size; a message is split into fragments.
            step_duration_s: Simulated time between environment steps (sets offered load).
            deadline_ms: A message slower than this is stale and counts as lost.
                Defaults to one step duration.
            background_vehicles: Extra contending stations that are not agents (density).
            background_load_bps: Load each background vehicle offers.
        """
        if obs_bytes <= 0 or mtu_bytes <= 0 or step_duration_s <= 0:
            msg = "obs_bytes, mtu_bytes and step_duration_s must be positive"
            raise ValueError(msg)
        if background_vehicles < 0:
            msg = "background_vehicles must be >= 0"
            raise ValueError(msg)
        self._lm = link_model
        self._obs_bytes = obs_bytes
        self._dets_per_frame = max(1, mtu_bytes // obs_bytes)
        self._step_s = step_duration_s
        self._deadline_ms = deadline_ms if deadline_ms is not None else step_duration_s * 1e3
        self._bg_n = background_vehicles
        self._bg_load = background_load_bps

    def _contenders(self, n_agents: int) -> int:
        return max(1, n_agents) + self._bg_n

    def _load_bps(self, bytes_this_step: int) -> float:
        return bytes_this_step * 8.0 / self._step_s

    def _others_load(self, other_bytes: int) -> float:
        return self._load_bps(other_bytes) + self._bg_n * self._bg_load

    def observe(self, distance_m: float, n_agents: int, other_bytes: int) -> ChannelObservation:
        load = self._others_load(other_bytes)
        n = self._contenders(n_agents)
        duty = self._lm.channel_busy_ratio(load)
        return ChannelObservation(
            link_quality=float(np.clip(1.0 - self._lm.frame_error_rate(distance_m), 0.0, 1.0)),
            collision_prob=float(np.clip(self._lm.collision_probability(n, duty), 0.0, 1.0)),
            busy_ratio=float(np.clip(duty, 0.0, 1.0)),
        )

    def deliver(
        self,
        n_detections: int,
        distance_m: float,
        n_agents: int,
        own_bytes: int,
        other_bytes: int,
        rng: np.random.Generator,
    ) -> DeliveryResult:
        if n_detections <= 0:
            return DeliveryResult([], 0, 0.0, 0.0, False)

        message_bytes = n_detections * self._obs_bytes
        load = self._others_load(other_bytes) + self._load_bps(own_bytes)
        lc = self._lm.evaluate(distance_m, self._contenders(n_agents), load, message_bytes)

        if lc.latency_ms > self._deadline_ms:
            return DeliveryResult([False] * n_detections, int(lc.fragments),
                                  float(lc.loss_rate), float(lc.latency_ms), True)

        # Each fragment survives or not independently; a detection arrives iff its fragment does.
        frame_loss = 1.0 - (1.0 - lc.frame_error_rate) * (1.0 - lc.collision_prob)
        n_frag = math.ceil(n_detections / self._dets_per_frame)
        survives = rng.random(n_frag) >= frame_loss
        delivered = [bool(survives[i // self._dets_per_frame]) for i in range(n_detections)]
        return DeliveryResult(delivered, n_frag, float(lc.loss_rate), float(lc.latency_ms), False)
