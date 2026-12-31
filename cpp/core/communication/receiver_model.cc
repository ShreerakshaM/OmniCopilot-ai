// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/communication/receiver_model.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace omnicopilot {

namespace {

double HorizontalDistance(const Position3D& a, const Position3D& b) {
  return std::hypot(a.x - b.x, a.y - b.y);
}

}  // namespace

struct ReceiverModel::Impl {
  ReceiverModelConfig config;
  std::unordered_map<std::string, ReceiverBelief> beliefs;
  double last_tick_s = std::numeric_limits<double>::lowest();

  /// Believed confidence after decaying from `known.last_informed_time_s`.
  double DecayedConfidence(const ReceiverBelief::KnownEntity& known,
                           double now_s) const {
    const double age = std::max(0.0, now_s - known.last_informed_time_s);
    const double halflife = std::max(config.belief_decay_halflife_s, 1e-6);
    return known.estimated_confidence * std::exp2(-age / halflife);
  }

  /// Find the entry the receiver most plausibly holds for this observation.
  const ReceiverBelief::KnownEntity* Find(const ReceiverBelief& belief,
                                          const Observation& obs) const {
    if (!obs.track_id.empty()) {
      for (const auto& known : belief.known_entities) {
        if (known.entity_id == obs.track_id) return &known;
      }
      return nullptr;
    }
    // No track ID: nearest known entity within the matching radius.
    const ReceiverBelief::KnownEntity* best = nullptr;
    double best_dist = config.spatial_match_radius_m;
    for (const auto& known : belief.known_entities) {
      if (!known.has_position) continue;
      const double d = HorizontalDistance(known.position, obs.position);
      if (d <= best_dist) {
        best_dist = d;
        best = &known;
      }
    }
    return best;
  }
};

ReceiverModel::ReceiverModel(ReceiverModelConfig config)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = std::move(config);
}

ReceiverModel::~ReceiverModel() = default;
ReceiverModel::ReceiverModel(ReceiverModel&&) noexcept = default;
ReceiverModel& ReceiverModel::operator=(ReceiverModel&&) noexcept = default;

void ReceiverModel::RegisterAgent(const std::string& agent_id,
                                  Position3D initial_position) {
  ReceiverBelief belief;
  belief.agent_id = agent_id;
  belief.position = initial_position;
  impl_->beliefs.emplace(agent_id, std::move(belief));
}

void ReceiverModel::UpdateAgentPosition(const std::string& agent_id,
                                        Position3D position) {
  auto it = impl_->beliefs.find(agent_id);
  if (it != impl_->beliefs.end()) it->second.position = position;
}

void ReceiverModel::RecordTransmission(const std::string& receiver_id,
                                       const std::string& entity_id,
                                       double confidence, double time_s) {
  auto it = impl_->beliefs.find(receiver_id);
  if (it == impl_->beliefs.end()) return;

  for (auto& known : it->second.known_entities) {
    if (known.entity_id == entity_id) {
      known.estimated_confidence = confidence;
      known.last_informed_time_s = time_s;
      return;
    }
  }
  ReceiverBelief::KnownEntity known;
  known.entity_id = entity_id;
  known.estimated_confidence = confidence;
  known.last_informed_time_s = time_s;
  it->second.known_entities.push_back(std::move(known));
}

void ReceiverModel::RecordTransmission(const std::string& receiver_id,
                                       const std::string& entity_id,
                                       const Position3D& position,
                                       double confidence, double time_s) {
  auto it = impl_->beliefs.find(receiver_id);
  if (it == impl_->beliefs.end()) return;

  for (auto& known : it->second.known_entities) {
    if (known.entity_id == entity_id) {
      known.estimated_confidence = confidence;
      known.last_informed_time_s = time_s;
      known.position = position;
      known.has_position = true;
      return;
    }
  }
  ReceiverBelief::KnownEntity known;
  known.entity_id = entity_id;
  known.estimated_confidence = confidence;
  known.last_informed_time_s = time_s;
  known.position = position;
  known.has_position = true;
  it->second.known_entities.push_back(std::move(known));
}

double ReceiverModel::EstimateNovelty(const std::string& receiver_id,
                                      const Observation& obs,
                                      double current_time_s) const {
  auto it = impl_->beliefs.find(receiver_id);
  if (it == impl_->beliefs.end()) return 1.0;

  const auto* known = impl_->Find(it->second, obs);
  if (known == nullptr) return 1.0;  // Completely new information.

  const double believed =
      std::clamp(impl_->DecayedConfidence(*known, current_time_s), 0.0, 1.0);
  double novelty = 1.0 - believed;

  // The receiver knows the entity, but it may have moved since they were told.
  if (known->has_position) {
    const double scale = std::max(impl_->config.position_change_scale_m, 1e-6);
    const double moved =
        std::clamp(HorizontalDistance(known->position, obs.position) / scale,
                   0.0, 1.0);
    novelty = std::max(novelty, moved);
  }
  return std::clamp(novelty, 0.0, 1.0);
}

double ReceiverModel::EstimateInformationGain(const std::string& receiver_id,
                                              const Observation& obs,
                                              double current_time_s) const {
  const double novelty = EstimateNovelty(receiver_id, obs, current_time_s);
  return novelty * std::clamp(obs.confidence, 0.0, 1.0);
}

double ReceiverModel::NoveltyThreshold() const {
  return impl_->config.novelty_threshold;
}

const ReceiverBelief* ReceiverModel::GetBelief(
    const std::string& agent_id) const {
  auto it = impl_->beliefs.find(agent_id);
  if (it != impl_->beliefs.end()) return &it->second;
  return nullptr;
}

void ReceiverModel::Tick(double current_time_s) {
  if (current_time_s <= impl_->last_tick_s) return;
  impl_->last_tick_s = current_time_s;

  for (auto& [id, belief] : impl_->beliefs) {
    auto& known = belief.known_entities;
    known.erase(std::remove_if(known.begin(), known.end(),
                               [&](const ReceiverBelief::KnownEntity& k) {
                                 return impl_->DecayedConfidence(
                                            k, current_time_s) <
                                        impl_->config.prune_threshold;
                               }),
                known.end());
  }
}

}  // namespace omnicopilot
