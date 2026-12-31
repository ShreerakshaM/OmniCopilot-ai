"""Active vs. passive information acquisition: do requests find hidden objects faster?

Setting: one EGO agent builds a world model from its own detections plus whatever the other
agents send it. Objects the ego's own detector misses ("hidden" objects) can only come from
others. Two ways to get them:

PASSIVE  each other agent pushes its top-``passive_k`` detections every step (no request).
ACTIVE   in addition, the ego probes its least-covered sectors. For each probe it asks the
         InfoValueEstimator/SourceSelector which agent to query, sends a (small) request via
         the RequestManager, and the responder replies with detections inside the region that
         are NOVEL to the ego (not within the association radius of an entity the ego
         already holds) -- the receiver-aware "pull" that Where2comm calls a request map.

Everything arrives with latency: pushes after ``delay_steps``, request + response after
``2 * delay_steps``. Metrics (per hidden object, in frames; objects never found are CENSORED
at the end of the scenario, so a method cannot look fast by never finding things):
  - time to detection (TTD): frames from first being visible to ANY agent to being held by
    the ego with confidence >= ``conf_threshold``;
  - fraction found within N frames; bytes spent (pushes + requests + responses).

The simulation needs only the compiled ``_omnicopilot_cpp`` module (WorldModel, request
machinery) and pre-extracted per-frame detections, so it is testable with fakes.
HONEST CAVEAT: detections are simulated; there is no road map, so "blind sectors" are a
geometric proxy; region probes, not entity-specific queries, are what finds unseen objects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass
class AcquisitionConfig:
    """Parameters of the active/passive simulation."""

    active: bool = False
    passive_k: int = 3  # detections each non-ego agent pushes per step
    delay_steps: int = 1  # one-way latency in frames
    max_requests_per_step: int = 2
    n_sectors: int = 8
    probe_radius_m: float = 40.0  # sector probe centre distance AND region radius
    response_max: int = 5
    conf_threshold: float = 0.3  # an entity at/above this counts as "held"
    detect_radius_m: float = 3.0  # entity-to-GT match radius
    assoc_radius_m: float = 2.5  # "already known to the ego" radius for novelty
    obs_bytes: int = 256
    request_bytes: int = 64
    step_s: float = 0.1
    push_trust: float = 0.7


@dataclass
class FrameData:
    """Everything the simulation needs for one frame (extracted from the dataset)."""

    dets: dict[str, list[Any]]  # agent id -> Detection3D-like (position, confidence)
    gt: npt.NDArray[np.float64]  # (K, 3) deduplicated ground-truth centres (world)
    agent_xyz: dict[str, npt.NDArray[np.float64]]  # agent id -> world position


@dataclass
class ObjectOutcome:
    track_id: int
    first_visible: int  # first frame any agent's detector produced a detection near it
    ego_saw_at_first: bool  # ego's OWN detector had it at that frame
    detected_at: int | None  # first frame the ego held it (None = never)
    ttd: int  # frames; censored at scenario end when never detected
    censored: bool


@dataclass
class AcquisitionResult:
    outcomes: list[ObjectOutcome] = field(default_factory=list)
    bytes_push: int = 0
    bytes_request: int = 0
    bytes_response: int = 0
    n_requests: int = 0
    n_frames: int = 0

    @property
    def bytes_total(self) -> int:
        return self.bytes_push + self.bytes_request + self.bytes_response

    def hidden(self) -> list[ObjectOutcome]:
        """Objects the ego's own detector did not have when they first became visible."""
        return [o for o in self.outcomes if not o.ego_saw_at_first]

    def mean_ttd(self) -> float:
        h = self.hidden()
        return float(np.mean([o.ttd for o in h])) if h else float("nan")

    def found_within(self, n_frames: int) -> float:
        h = self.hidden()
        if not h:
            return float("nan")
        return float(np.mean([o.detected_at is not None and o.ttd <= n_frames for o in h]))


def link_gt_tracks(
    gt_per_frame: list[npt.NDArray[np.float64]], max_dist_m: float = 3.0
) -> list[npt.NDArray[np.int64]]:
    """Give ground-truth objects persistent ids across frames (greedy nearest neighbour).

    An object is linked to the closest unclaimed previous-frame object within `max_dist_m`;
    otherwise it starts a new id.
    """
    ids_per_frame: list[npt.NDArray[np.int64]] = []
    prev_pos = np.zeros((0, 2))
    prev_ids = np.zeros(0, dtype=np.int64)
    next_id = 0
    for gt in gt_per_frame:
        pos = np.asarray(gt, dtype=np.float64).reshape(-1, 3)[:, :2]
        ids = np.full(len(pos), -1, dtype=np.int64)
        claimed: set[int] = set()
        if len(prev_pos) and len(pos):
            d = np.linalg.norm(pos[:, None, :] - prev_pos[None, :, :], axis=2)
            for flat in np.argsort(d, axis=None):
                i, j = divmod(int(flat), d.shape[1])
                if d[i, j] > max_dist_m:
                    break
                if ids[i] == -1 and j not in claimed:
                    ids[i] = prev_ids[j]
                    claimed.add(j)
        for i in range(len(pos)):
            if ids[i] == -1:
                ids[i] = next_id
                next_id += 1
        ids_per_frame.append(ids)
        prev_pos, prev_ids = pos, ids
    return ids_per_frame


def _near(points_xy: npt.NDArray[np.float64], centre_xy: npt.NDArray[np.float64],
          radius: float) -> npt.NDArray[np.bool_]:
    if len(points_xy) == 0:
        return np.zeros(0, dtype=bool)
    return np.linalg.norm(points_xy - centre_xy, axis=1) <= radius


def _make_obs(oc: Any, agent_id: str, tag: str, det: Any, t_s: float) -> Any:
    o = oc.Observation()
    o.observation_id = tag
    o.agent_id = agent_id
    o.object_class = oc.ObjectClass.VEHICLE
    o.position.x, o.position.y, o.position.z = (float(v) for v in det.position[:3])
    o.confidence = float(det.confidence)
    o.timestamp_s = t_s
    return o


def simulate_scenario(oc: Any, frames: list[FrameData], ego_id: str,
                      cfg: AcquisitionConfig) -> AcquisitionResult:
    """Run the active/passive simulation over consecutive frames of one scenario."""
    res = AcquisitionResult(n_frames=len(frames))
    if not frames:
        return res

    others = sorted({a for f in frames for a in f.dets if a != ego_id})
    wcfg = oc.WorldModelConfig()
    wcfg.max_entities = 2000
    wcfg.fusion.association_max_distance_m = cfg.assoc_radius_m
    wm = oc.WorldModel(wcfg)

    estimator = oc.InfoValueEstimator()
    selector = oc.SourceSelector(oc.SourceSelectionConfig())
    manager = oc.RequestManager(oc.RequestManagerConfig())

    # Arrivals scheduled for later frames: (arrival_frame, sender, [observations], request_id|None)
    inbox: list[tuple[int, str, list[Any], str | None]] = []
    last_probed = np.full(cfg.n_sectors, -1, dtype=np.int64)  # Frame each sector was last probed.
    gt_ids = link_gt_tracks([f.gt for f in frames])
    first_visible: dict[int, int] = {}
    ego_saw_first: dict[int, bool] = {}
    detected_at: dict[int, int] = {}

    for t, frame in enumerate(frames):
        now = t * cfg.step_s
        # 1. Deliver everything due.
        due = [m for m in inbox if m[0] <= t]
        inbox = [m for m in inbox if m[0] > t]
        for _, sender, obs, req_id in due:
            if obs:
                wm.ingest_observations(obs, cfg.push_trust)
            if req_id is not None:
                manager.record_response(req_id, obs, now)
        # 2. Ego's own detections.
        ego_dets = frame.dets.get(ego_id, [])
        if ego_dets:
            wm.ingest_observations(
                [_make_obs(oc, ego_id, f"{ego_id}_{t}_{j}", d, now) for j, d in enumerate(ego_dets)],
                1.0)
        wm.tick(now)
        manager.tick(now)

        # 3. Passive pushes from every other agent.
        for aid in others:
            dets = sorted(frame.dets.get(aid, []), key=lambda d: -d.confidence)[: cfg.passive_k]
            if dets:
                obs = [_make_obs(oc, aid, f"{aid}_{t}_{j}", d, now) for j, d in enumerate(dets)]
                inbox.append((t + cfg.delay_steps, aid, obs, None))
                res.bytes_push += len(obs) * cfg.obs_bytes

        # 4. Active region probes.
        if cfg.active and others:
            _probe(oc, wm, frame, ego_id, others, t, now, cfg, estimator, selector, manager,
                   inbox, res, last_probed)

        # 5. Score: who is visible to anyone, who does the ego hold?
        entities = list(wm.get_entities())
        ent_xy = np.array([[e.position.x, e.position.y] for e in entities if e.confidence >= cfg.conf_threshold]
                          ).reshape(-1, 2)
        det_xy = {a: np.array([d.position[:2] for d in ds]).reshape(-1, 2)
                  for a, ds in frame.dets.items()}
        for k, oid in enumerate(gt_ids[t]):
            oid = int(oid)
            c = frame.gt[k, :2]
            if oid not in first_visible and any(
                    _near(xy, c, cfg.detect_radius_m).any() for xy in det_xy.values()):
                first_visible[oid] = t
                ego_saw_first[oid] = bool(_near(det_xy.get(ego_id, np.zeros((0, 2))), c,
                                                cfg.detect_radius_m).any())
            if oid not in detected_at and _near(ent_xy, c, cfg.detect_radius_m).any():
                detected_at[oid] = t

    last = len(frames) - 1
    for oid, t0 in sorted(first_visible.items()):
        td = detected_at.get(oid)
        # An object the ego already held before anyone "saw" it counts as detected at t0.
        td_eff = max(td, t0) if td is not None else None
        res.outcomes.append(ObjectOutcome(
            track_id=oid, first_visible=t0, ego_saw_at_first=ego_saw_first[oid],
            detected_at=td_eff, ttd=(td_eff - t0) if td_eff is not None else (last - t0),
            censored=td_eff is None))
    return res


def _sector_of(dx: float, dy: float, n: int) -> int:
    return int(((math.atan2(dy, dx) + math.pi) / (2 * math.pi)) * n) % n


def _probe(oc: Any, wm: Any, frame: FrameData, ego_id: str, others: list[str], t: int,
           now: float, cfg: AcquisitionConfig, estimator: Any, selector: Any,
           manager: Any, inbox: list, res: AcquisitionResult,
           last_probed: npt.NDArray[np.int64]) -> None:
    ego_xyz = np.asarray(frame.agent_xyz[ego_id], dtype=np.float64)
    entities = list(wm.get_entities())
    known_xy = np.array([[e.position.x, e.position.y] for e in entities]).reshape(-1, 2)

    # Sector coverage = entities the ego holds in each sector (fewest first).
    coverage = np.zeros(cfg.n_sectors)
    for x, y in known_xy:
        coverage[_sector_of(x - ego_xyz[0], y - ego_xyz[1], cfg.n_sectors)] += 1
    outstanding: dict[str, int] = {}
    for r in manager.get_pending_requests():
        outstanding[r.target_agent_id] = outstanding.get(r.target_agent_id, 0) + 1

    # Least covered first; among equals, the sector probed longest ago (so probes rotate
    # instead of hammering the same empty sector while others stay unexplored).
    order = sorted(range(cfg.n_sectors), key=lambda k: (coverage[k], last_probed[k], k))
    sent = 0
    for sector in order:
        if sent >= cfg.max_requests_per_step:
            break
        ang = -math.pi + (sector + 0.5) * 2 * math.pi / cfg.n_sectors
        centre = ego_xyz[:2] + cfg.probe_radius_m * np.array([math.cos(ang), math.sin(ang)])

        target = oc.TrackedEntity()  # Pseudo-entity: "we know nothing about this region".
        target.position.x, target.position.y, target.position.z = float(centre[0]), float(centre[1]), 0.0
        target.confidence = 0.0
        target.position_uncertainty_m = 10.0
        positions = []
        for a in others:
            p = oc.Position3D()
            p.x, p.y, p.z = (float(v) for v in frame.agent_xyz[a][:3])
            positions.append(p)
        estimates = estimator.estimate(target, others, positions, [1.0] * len(others))
        chosen = selector.select(estimates, outstanding)
        if not chosen:
            continue
        agent = chosen[0]
        loc = oc.Position3D()
        loc.x, loc.y, loc.z = float(centre[0]), float(centre[1]), 0.0
        gain = next((e.net_value for e in estimates if e.agent_id == agent), 0.0)
        req_id = manager.submit_request(agent, "", loc, now, gain)
        if not req_id:
            continue
        sent += 1
        last_probed[sector] = t
        outstanding[agent] = outstanding.get(agent, 0) + 1
        res.n_requests += 1
        res.bytes_request += cfg.request_bytes

        # The responder replies with detections in the region that are novel to the ego.
        replies = []
        for j, d in enumerate(sorted(frame.dets.get(agent, []), key=lambda d: -d.confidence)):
            p = np.asarray(d.position[:2], dtype=np.float64)
            if np.linalg.norm(p - centre) > cfg.probe_radius_m:
                continue
            if len(known_xy) and np.linalg.norm(known_xy - p, axis=1).min() <= cfg.assoc_radius_m:
                continue
            replies.append(_make_obs(oc, agent, f"{agent}_{t}_resp{j}", d, now))
            if len(replies) >= cfg.response_max:
                break
        res.bytes_response += len(replies) * cfg.obs_bytes
        inbox.append((t + 2 * cfg.delay_steps, agent, replies, req_id))


def compare(passive: AcquisitionResult, active: AcquisitionResult,
            within_frames: int = 3) -> dict[str, float]:
    """Summary of the active-vs-passive difference on one set of scenarios."""
    p_ttd, a_ttd = passive.mean_ttd(), active.mean_ttd()
    return {
        "hidden_objects": float(len(passive.hidden())),
        "passive_mean_ttd": p_ttd,
        "active_mean_ttd": a_ttd,
        "ttd_speedup_pct": (100.0 * (p_ttd - a_ttd) / p_ttd) if p_ttd and p_ttd > 0 else float("nan"),
        f"passive_found_within_{within_frames}": passive.found_within(within_frames),
        f"active_found_within_{within_frames}": active.found_within(within_frames),
        "passive_bytes": float(passive.bytes_total),
        "active_bytes": float(active.bytes_total),
        "active_requests": float(active.n_requests),
    }
