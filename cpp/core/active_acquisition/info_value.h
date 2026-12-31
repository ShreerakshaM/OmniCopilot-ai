// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// InfoValue — Estimate the information value of querying a specific agent.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cpp/core/world_model/entity.h"

namespace omnicopilot {

/// Estimated information value from querying an agent.
struct InfoValueEstimate {
  std::string agent_id;
  double expected_information_gain = 0.0;  // [0, 1].
  double expected_uncertainty_reduction = 0.0;
  double cost = 0.0;                       // Communication cost.
  double net_value = 0.0;                  // gain - cost.
};

/// Tunables for the information-value model.
struct InfoValueConfig {
  /// Range (m) beyond which an agent is assumed to see nothing useful. Visibility
  /// falls linearly from 1 at the target to 0 at this range.
  double sensor_range_m = 100.0;

  /// Position uncertainty (m) at which the "need" for information saturates.
  double uncertainty_scale_m = 5.0;

  /// Fraction of the target's position uncertainty a perfect answer removes.
  double max_uncertainty_reduction_fraction = 0.5;

  /// Multiplier on need for safety-critical targets (result is clamped to 1).
  double safety_critical_boost = 1.25;

  /// Fixed cost of any request, plus a cost per metre to the queried agent
  /// (farther agents need longer, less reliable links).
  double cost_base = 0.05;
  double cost_per_meter = 0.0005;
};

/// Estimates the information value of querying specific agents about uncertain entities.
///
/// Model: gain = need x trust x visibility, where
///   need       = max(1 - entity confidence, position_uncertainty / scale)
///                (boosted for safety-critical entities, clamped to [0, 1]),
///   trust      = the agent's trust score (clamped to [0, 1]),
///   visibility = linear falloff with distance to the target.
/// net_value = gain - cost.
class InfoValueEstimator {
 public:
  InfoValueEstimator();
  explicit InfoValueEstimator(InfoValueConfig config);
  ~InfoValueEstimator();

  /// Estimate the information value of querying each available agent about a target entity.
  /// @param target The entity we want more information about.
  /// @param available_agents Agents that could potentially provide information.
  /// @param agent_positions Current positions of available agents.
  /// @param agent_trusts Trust scores of available agents.
  /// @return Agents ranked by net value (highest first, ties by agent id).
  ///         Empty if the three input vectors differ in length. Agents with a
  ///         non-finite position are skipped.
  std::vector<InfoValueEstimate> Estimate(
      const TrackedEntity& target,
      const std::vector<std::string>& available_agents,
      const std::vector<Position3D>& agent_positions,
      const std::vector<double>& agent_trusts) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnicopilot
