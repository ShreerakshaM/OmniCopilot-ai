// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/active_acquisition/info_value.h"

#include <algorithm>
#include <cmath>

namespace omnicopilot {

struct InfoValueEstimator::Impl {
  InfoValueConfig config;
};

InfoValueEstimator::InfoValueEstimator() : impl_(std::make_unique<Impl>()) {}
InfoValueEstimator::InfoValueEstimator(InfoValueConfig config)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = config;
}
InfoValueEstimator::~InfoValueEstimator() = default;

std::vector<InfoValueEstimate> InfoValueEstimator::Estimate(
    const TrackedEntity& target,
    const std::vector<std::string>& available_agents,
    const std::vector<Position3D>& agent_positions,
    const std::vector<double>& agent_trusts) const {
  const InfoValueConfig& cfg = impl_->config;
  if (agent_positions.size() != available_agents.size() ||
      agent_trusts.size() != available_agents.size()) {
    return {};
  }

  const double confidence_gap = std::clamp(1.0 - target.confidence, 0.0, 1.0);
  const double uncertainty_gap = std::clamp(
      target.position_uncertainty_m / std::max(cfg.uncertainty_scale_m, 1e-9),
      0.0, 1.0);
  double need = std::max(confidence_gap, uncertainty_gap);
  if (target.is_safety_critical) need *= cfg.safety_critical_boost;
  need = std::clamp(need, 0.0, 1.0);

  std::vector<InfoValueEstimate> out;
  out.reserve(available_agents.size());
  for (size_t i = 0; i < available_agents.size(); ++i) {
    const Position3D& pos = agent_positions[i];
    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) || !std::isfinite(pos.z)) {
      continue;
    }
    const double dist = pos.DistanceTo(target.position);
    const double visibility =
        std::clamp(1.0 - dist / std::max(cfg.sensor_range_m, 1e-9), 0.0, 1.0);
    const double trust = std::clamp(agent_trusts[i], 0.0, 1.0);

    InfoValueEstimate e;
    e.agent_id = available_agents[i];
    e.expected_information_gain = need * trust * visibility;
    e.expected_uncertainty_reduction = target.position_uncertainty_m *
                                       cfg.max_uncertainty_reduction_fraction *
                                       trust * visibility;
    e.cost = cfg.cost_base + cfg.cost_per_meter * dist;
    e.net_value = e.expected_information_gain - e.cost;
    out.push_back(std::move(e));
  }

  std::sort(out.begin(), out.end(),
            [](const InfoValueEstimate& a, const InfoValueEstimate& b) {
              if (a.net_value != b.net_value) return a.net_value > b.net_value;
              return a.agent_id < b.agent_id;
            });
  return out;
}

}  // namespace omnicopilot
