// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/trust/anomaly.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace omnicopilot {

namespace {

bool Finite(double v) { return std::isfinite(v); }

double MaxSpeedFor(ObjectClass c, const AnomalyConfig& cfg) {
  switch (c) {
    case ObjectClass::kPedestrian:
      return cfg.max_pedestrian_speed_mps;
    case ObjectClass::kCyclist:
      return cfg.max_cyclist_speed_mps;
    case ObjectClass::kStaticObstacle:
    case ObjectClass::kTrafficSign:
    case ObjectClass::kTrafficLight:
      return 1.0;  // Static things do not move.
    default:
      return cfg.max_vehicle_speed_mps;
  }
}

double Clamp01(double v) { return std::clamp(v, 0.0, 1.0); }

double Median(std::vector<double> v) {
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + static_cast<long>(mid), v.end());
  double hi = v[mid];
  if (v.size() % 2 == 1) return hi;
  const double lo = *std::max_element(v.begin(), v.begin() + static_cast<long>(mid));
  return 0.5 * (lo + hi);
}

AnomalyReport MakeReport(const Observation& obs, AnomalyType type,
                         double severity, std::string description) {
  AnomalyReport r;
  r.agent_id = obs.agent_id;
  r.type = type;
  r.severity = Clamp01(severity);
  r.description = std::move(description);
  r.timestamp_s = obs.timestamp_s;
  return r;
}

}  // namespace

struct AnomalyDetector::Impl {
  AnomalyConfig config;
};

AnomalyDetector::AnomalyDetector() : impl_(std::make_unique<Impl>()) {}
AnomalyDetector::AnomalyDetector(AnomalyConfig config)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = config;
}
AnomalyDetector::~AnomalyDetector() = default;

std::vector<AnomalyReport> AnomalyDetector::Check(
    const Observation& obs,
    const std::vector<TrackedEntity>& world_state) const {
  const AnomalyConfig& cfg = impl_->config;
  std::vector<AnomalyReport> reports;

  // Non-finite numbers poison every downstream filter; report and stop.
  if (!Finite(obs.position.x) || !Finite(obs.position.y) ||
      !Finite(obs.position.z) || !Finite(obs.velocity.vx) ||
      !Finite(obs.velocity.vy) || !Finite(obs.velocity.vz) ||
      !Finite(obs.confidence) || !Finite(obs.timestamp_s)) {
    reports.push_back(MakeReport(obs, AnomalyType::kPhysicsViolation, 1.0,
                                 "non-finite value in observation"));
    return reports;
  }

  if (obs.confidence < 0.0 || obs.confidence > 1.0) {
    reports.push_back(MakeReport(obs, AnomalyType::kPhysicsViolation, 0.6,
                                 "confidence outside [0, 1]"));
  }

  const double max_speed = MaxSpeedFor(obs.object_class, cfg);
  const double speed = obs.velocity.Magnitude();
  if (speed > max_speed) {
    reports.push_back(MakeReport(
        obs, AnomalyType::kPhysicsViolation,
        (speed - max_speed) / max_speed + 0.5,
        "speed " + std::to_string(speed) + " m/s exceeds " +
            std::to_string(max_speed) + " m/s for class"));
  }

  const double dims[3] = {obs.length, obs.width, obs.height};
  for (double d : dims) {
    if (!Finite(d) || d < 0.0 || d > cfg.max_dimension_m) {
      reports.push_back(MakeReport(obs, AnomalyType::kPhysicsViolation, 0.7,
                                   "implausible bounding-box dimension"));
      break;
    }
  }

  // Temporal consistency: only for observations that name their track, since
  // matching by position alone would turn a teleporting object into a "new" one.
  if (!obs.track_id.empty()) {
    for (const auto& entity : world_state) {
      if (entity.entity_id != obs.track_id) continue;
      const double dt = std::max(0.0, obs.timestamp_s - entity.last_updated_s);
      const double allowed = max_speed * dt + cfg.temporal_slack_m +
                             3.0 * entity.position_uncertainty_m;
      const double moved = std::hypot(obs.position.x - entity.position.x,
                                      obs.position.y - entity.position.y);
      if (moved > allowed) {
        reports.push_back(MakeReport(
            obs, AnomalyType::kTemporalInconsistency,
            (moved - allowed) / allowed + 0.3,
            "track " + obs.track_id + " jumped " + std::to_string(moved) +
                " m; at most " + std::to_string(allowed) + " m plausible"));
      }
      break;
    }
  }

  return reports;
}

std::vector<AnomalyReport> AnomalyDetector::CheckConsensus(
    const Observation& obs, const std::vector<Observation>& others) const {
  const AnomalyConfig& cfg = impl_->config;
  std::vector<AnomalyReport> reports;

  std::vector<const Observation*> peers;
  for (const auto& o : others) {
    if (o.agent_id != obs.agent_id && Finite(o.position.x) &&
        Finite(o.position.y)) {
      peers.push_back(&o);
    }
  }
  if (peers.size() < cfg.min_consensus_peers) return reports;

  std::vector<double> xs, ys;
  xs.reserve(peers.size());
  ys.reserve(peers.size());
  for (const auto* p : peers) {
    xs.push_back(p->position.x);
    ys.push_back(p->position.y);
  }
  const double dev =
      std::hypot(obs.position.x - Median(xs), obs.position.y - Median(ys));
  if (dev > cfg.consensus_deviation_m) {
    // Severity: just past the threshold is mild, 3x the threshold is maximal.
    const double severity =
        std::max(0.1, dev / (2.0 * cfg.consensus_deviation_m) - 0.5);
    reports.push_back(MakeReport(
        obs, AnomalyType::kConsensusDeviation, severity,
        "position " + std::to_string(dev) + " m from peer median (" +
            std::to_string(peers.size()) + " peers)"));
  }

  // Class disagreement against a strict majority of known peer classes.
  if (obs.object_class != ObjectClass::kUnknown) {
    std::map<ObjectClass, size_t> votes;
    size_t known = 0;
    for (const auto* p : peers) {
      if (p->object_class == ObjectClass::kUnknown) continue;
      ++votes[p->object_class];
      ++known;
    }
    for (const auto& [cls, n] : votes) {
      if (cls != obs.object_class && 2 * n > known) {
        reports.push_back(MakeReport(obs, AnomalyType::kConsensusDeviation, 0.5,
                                     "class disagrees with peer majority"));
        break;
      }
    }
  }

  return reports;
}

}  // namespace omnicopilot
