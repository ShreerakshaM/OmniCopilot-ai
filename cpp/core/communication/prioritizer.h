// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// Prioritizer — Hand-designed message prioritization baseline.
// Scores observations by safety relevance, novelty, confidence, and receiver benefit.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cpp/core/communication/receiver_model.h"
#include "cpp/core/world_model/entity.h"

namespace omnicopilot {

/// Prioritization weights (configurable per experiment).
struct PrioritizationWeights {
  double safety_relevance = 0.35;
  double confidence = 0.15;
  double novelty = 0.20;
  double time_sensitivity = 0.15;
  double receiver_benefit = 0.15;
};

/// A scored observation ready for transmission decision.
struct ScoredObservation {
  Observation observation;
  double total_score = 0.0;

  // Score breakdown (for interpretability / logging).
  double safety_score = 0.0;
  double confidence_score = 0.0;
  double novelty_score = 0.0;
  double time_sensitivity_score = 0.0;
  double receiver_benefit_score = 0.0;

  // Target receiver (empty = broadcast).
  std::string target_receiver;
};

/// Selection result from the prioritizer.
struct PrioritizationResult {
  std::vector<ScoredObservation> selected;     // Observations to transmit.
  std::vector<ScoredObservation> suppressed;   // Observations NOT transmitted.
  double total_selected_value = 0.0;
  double total_suppressed_value = 0.0;
};

/// Hand-designed observation prioritizer (baseline).
///
/// Scores each observation using a weighted combination of factors,
/// then selects the top-K within the available bandwidth budget.
class Prioritizer {
 public:
  explicit Prioritizer(PrioritizationWeights weights);
  ~Prioritizer();

  Prioritizer(const Prioritizer&) = delete;
  Prioritizer& operator=(const Prioritizer&) = delete;
  Prioritizer(Prioritizer&&) noexcept;
  Prioritizer& operator=(Prioritizer&&) noexcept;

  /// Score and select observations for transmission.
  /// @param observations All observations available for this timestep.
  /// @param budget_bytes Maximum bytes available for transmission.
  /// @param bytes_per_observation Estimated bytes per serialized observation.
  /// @return Selected and suppressed observations with scores.
  PrioritizationResult Prioritize(const std::vector<Observation>& observations,
                                  uint32_t budget_bytes,
                                  uint32_t bytes_per_observation = 256) const;

  /// Score a single observation (without selection).
  ScoredObservation Score(const Observation& obs) const;

  /// Receiver-aware scoring: novelty and receiver benefit come from the
  /// receiver model's belief about `receiver_id` instead of neutral defaults.
  ScoredObservation ScoreForReceiver(const Observation& obs,
                                     const ReceiverModel& receiver_model,
                                     const std::string& receiver_id,
                                     double current_time_s) const;

  /// Receiver-aware selection. Observations the receiver most likely already
  /// knows (novelty below the receiver model's threshold) are suppressed
  /// without consuming budget; the rest are ranked and selected as in
  /// Prioritize(). Each result carries `target_receiver = receiver_id`.
  PrioritizationResult PrioritizeForReceiver(
      const std::vector<Observation>& observations,
      const ReceiverModel& receiver_model, const std::string& receiver_id,
      double current_time_s, uint32_t budget_bytes,
      uint32_t bytes_per_observation = 256) const;

  /// Update weights dynamically (e.g., based on scenario context).
  void SetWeights(PrioritizationWeights weights);

 private:
  double TotalScore(const ScoredObservation& scored) const;
  static void SelectWithinBudget(std::vector<ScoredObservation> scored,
                                 uint32_t budget_bytes,
                                 uint32_t bytes_per_observation,
                                 PrioritizationResult& result);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnicopilot
