// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// Anomaly — Detect anomalous/adversarial observations.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cpp/core/world_model/entity.h"

namespace omnicopilot {

/// Type of detected anomaly.
enum class AnomalyType : int {
  kPhysicsViolation = 0,      // Impossible kinematics.
  kConsensusDeviation = 1,    // Disagrees with majority.
  kTemporalInconsistency = 2, // Contradicts own previous observations.
  kStatisticalOutlier = 3,    // Sudden accuracy change.
};

/// A detected anomaly report.
struct AnomalyReport {
  std::string agent_id;
  AnomalyType type;
  double severity = 0.0;  // [0, 1].
  std::string description;
  double timestamp_s = 0.0;
};

/// Thresholds for anomaly detection.
struct AnomalyConfig {
  /// Plausible speed ceilings (m/s) by class group.
  double max_vehicle_speed_mps = 70.0;     // ~250 km/h.
  double max_pedestrian_speed_mps = 12.0;
  double max_cyclist_speed_mps = 25.0;

  /// Plausible bounding-box extent (m); anything outside is a violation.
  double max_dimension_m = 25.0;

  /// Slack (m) added to the distance an entity may have travelled between updates,
  /// on top of 3x its position uncertainty. Absorbs normal localization noise.
  double temporal_slack_m = 2.0;

  /// Observation vs. median of peers: deviation (m) beyond which it is anomalous.
  double consensus_deviation_m = 3.0;

  /// Minimum number of independent peer observations for a consensus check.
  uint32_t min_consensus_peers = 2;
};

/// Anomaly detector for incoming observations.
///
/// Stateless: every check depends only on its arguments, so it is safe to call
/// concurrently and in any order.
class AnomalyDetector {
 public:
  AnomalyDetector();
  explicit AnomalyDetector(AnomalyConfig config);
  ~AnomalyDetector();

  /// Check an observation for physical plausibility.
  ///  - kPhysicsViolation: non-finite values, confidence outside [0, 1],
  ///    speed beyond the class ceiling, or implausible bounding-box size.
  ///  - kTemporalInconsistency: the observation (with a non-empty track_id that
  ///    matches a tracked entity) is farther from that entity than it could
  ///    have travelled since the entity's last update.
  /// @return One report per violation found; empty if the observation is plausible.
  std::vector<AnomalyReport> Check(const Observation& obs,
                                   const std::vector<TrackedEntity>& world_state) const;

  /// Check if an observation deviates from consensus. Peers from the same agent
  /// as `obs` are ignored. Uses the per-axis median of peers (robust to a
  /// minority of outliers). Needs `min_consensus_peers` independent peers,
  /// otherwise returns no reports.
  /// Reports kConsensusDeviation for a position far from the median, and for a
  /// known class that differs from the peers' majority class.
  /// @param obs The observation to check.
  /// @param others Other observations of the same entity from different agents.
  std::vector<AnomalyReport> CheckConsensus(
      const Observation& obs,
      const std::vector<Observation>& others) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnicopilot
