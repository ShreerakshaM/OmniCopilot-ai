// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/communication/prioritizer.h"

#include <algorithm>
#include <cmath>

namespace omnicopilot {

struct Prioritizer::Impl {
  PrioritizationWeights weights;
};

Prioritizer::Prioritizer(PrioritizationWeights weights)
    : impl_(std::make_unique<Impl>()) {
  impl_->weights = std::move(weights);
}

Prioritizer::~Prioritizer() = default;
Prioritizer::Prioritizer(Prioritizer&&) noexcept = default;
Prioritizer& Prioritizer::operator=(Prioritizer&&) noexcept = default;

ScoredObservation Prioritizer::Score(const Observation& obs) const {
  ScoredObservation scored;
  scored.observation = obs;

  // Safety relevance: pedestrians and cyclists are highest priority,
  // then vehicles, then static objects.
  switch (obs.object_class) {
    case ObjectClass::kPedestrian:
      scored.safety_score = 1.0;
      break;
    case ObjectClass::kCyclist:
      scored.safety_score = 0.95;
      break;
    case ObjectClass::kMotorcycle:
      scored.safety_score = 0.85;
      break;
    case ObjectClass::kVehicle:
      scored.safety_score = 0.7;
      break;
    case ObjectClass::kTruck:
    case ObjectClass::kBus:
      scored.safety_score = 0.65;
      break;
    case ObjectClass::kStaticObstacle:
      scored.safety_score = 0.4;
      break;
    case ObjectClass::kTrafficSign:
    case ObjectClass::kTrafficLight:
      scored.safety_score = 0.3;
      break;
    default:
      scored.safety_score = 0.2;
      break;
  }

  // Confidence score: for a DETECTION-ACCURACY objective, prefer confident detections
  // (likely correct). Transmitting low-confidence detections pollutes the fused result,
  // so confidence maps monotonically to value. (The earlier "peak at 0.5" novelty-style
  // curve conflicted with the mAP objective — it preferred far/noisy detections.)
  scored.confidence_score = std::clamp(obs.confidence, 0.0, 1.0);

  // Novelty: without a receiver model we cannot measure true novelty. For an accuracy
  // objective we do NOT equate "low confidence" with "novel/valuable" (that preferred
  // likely-wrong detections). Use a neutral mid value so novelty neither rewards nor
  // penalizes until the receiver model (Task 4.3) supplies a real signal.
  scored.novelty_score = 0.5;

  // Time sensitivity: faster objects are more time-sensitive.
  double speed = obs.velocity.Magnitude();
  scored.time_sensitivity_score = std::clamp(speed / 20.0, 0.0, 1.0);

  // Receiver benefit: a confident, safety-relevant detection is the most beneficial to
  // share for accuracy (likely true AND important). Proportional to safety x confidence.
  scored.receiver_benefit_score = scored.safety_score * obs.confidence;

  scored.total_score = TotalScore(scored);
  return scored;
}

double Prioritizer::TotalScore(const ScoredObservation& scored) const {
  return impl_->weights.safety_relevance * scored.safety_score +
         impl_->weights.confidence * scored.confidence_score +
         impl_->weights.novelty * scored.novelty_score +
         impl_->weights.time_sensitivity * scored.time_sensitivity_score +
         impl_->weights.receiver_benefit * scored.receiver_benefit_score;
}

ScoredObservation Prioritizer::ScoreForReceiver(
    const Observation& obs, const ReceiverModel& receiver_model,
    const std::string& receiver_id, double current_time_s) const {
  ScoredObservation scored = Score(obs);
  scored.target_receiver = receiver_id;
  scored.novelty_score =
      receiver_model.EstimateNovelty(receiver_id, obs, current_time_s);
  // Benefit: how much the receiver's picture would improve, weighted by safety.
  scored.receiver_benefit_score =
      scored.safety_score *
      receiver_model.EstimateInformationGain(receiver_id, obs, current_time_s);
  scored.total_score = TotalScore(scored);
  return scored;
}

PrioritizationResult Prioritizer::PrioritizeForReceiver(
    const std::vector<Observation>& observations,
    const ReceiverModel& receiver_model, const std::string& receiver_id,
    double current_time_s, uint32_t budget_bytes,
    uint32_t bytes_per_observation) const {
  PrioritizationResult result;
  if (observations.empty()) return result;

  std::vector<ScoredObservation> candidates;
  candidates.reserve(observations.size());
  for (const auto& obs : observations) {
    ScoredObservation scored =
        ScoreForReceiver(obs, receiver_model, receiver_id, current_time_s);
    if (scored.novelty_score < receiver_model.NoveltyThreshold()) {
      result.total_suppressed_value += scored.total_score;
      result.suppressed.push_back(std::move(scored));
    } else {
      candidates.push_back(std::move(scored));
    }
  }

  SelectWithinBudget(std::move(candidates), budget_bytes, bytes_per_observation,
                     result);
  return result;
}

void Prioritizer::SelectWithinBudget(std::vector<ScoredObservation> scored,
                                     uint32_t budget_bytes,
                                     uint32_t bytes_per_observation,
                                     PrioritizationResult& result) {
  // Sort by total score (descending); stable so ties keep input order.
  std::stable_sort(scored.begin(), scored.end(),
                   [](const ScoredObservation& a, const ScoredObservation& b) {
                     return a.total_score > b.total_score;
                   });

  uint32_t remaining_budget = budget_bytes;
  for (auto& s : scored) {
    const double value = s.total_score;
    if (remaining_budget >= bytes_per_observation) {
      result.total_selected_value += value;
      result.selected.push_back(std::move(s));
      remaining_budget -= bytes_per_observation;
    } else {
      result.total_suppressed_value += value;
      result.suppressed.push_back(std::move(s));
    }
  }
}

PrioritizationResult Prioritizer::Prioritize(
    const std::vector<Observation>& observations, uint32_t budget_bytes,
    uint32_t bytes_per_observation) const {
  PrioritizationResult result;

  if (observations.empty() || budget_bytes == 0) {
    return result;
  }

  std::vector<ScoredObservation> scored;
  scored.reserve(observations.size());
  for (const auto& obs : observations) {
    scored.push_back(Score(obs));
  }

  SelectWithinBudget(std::move(scored), budget_bytes, bytes_per_observation,
                     result);
  return result;
}

void Prioritizer::SetWeights(PrioritizationWeights weights) {
  impl_->weights = std::move(weights);
}

}  // namespace omnicopilot
