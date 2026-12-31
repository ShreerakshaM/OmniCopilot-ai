// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// ReceiverModel — Maintains a belief model of what each receiver agent knows.
// Enables receiver-aware communication (suppress redundant information).

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cpp/core/world_model/entity.h"

namespace omnicopilot {

/// Configuration for receiver belief modelling.
struct ReceiverModelConfig {
  /// Half-life of our belief about what the receiver knows: after this many
  /// seconds without a refresh, the believed confidence is halved.
  double belief_decay_halflife_s = 2.0;

  /// Minimum novelty score to justify transmission.
  double novelty_threshold = 0.3;

  /// Observations without a track ID are matched to a known entity if they lie
  /// within this horizontal distance of it.
  double spatial_match_radius_m = 2.5;

  /// An entity that moved this far (horizontally) from the position the receiver
  /// last heard about is treated as fully novel again.
  double position_change_scale_m = 5.0;

  /// Known entities whose believed confidence decays below this are forgotten.
  double prune_threshold = 0.05;
};

/// Estimated belief state of a single receiver agent.
struct ReceiverBelief {
  std::string agent_id;

  /// Last known position of this agent.
  Position3D position;

  /// Estimated set of entity IDs this agent likely knows about.
  /// With associated confidence in their knowledge.
  struct KnownEntity {
    std::string entity_id;
    double estimated_confidence = 0.0;
    double last_informed_time_s = 0.0;
    /// Position the receiver was last told about (for spatial matching).
    Position3D position;
    bool has_position = false;
  };
  std::vector<KnownEntity> known_entities;
};

/// Receiver belief model — theory-of-mind for communication.
///
/// Maintains an estimate of what each receiver agent already knows,
/// so we can compute the novelty/value of sending specific information.
class ReceiverModel {
 public:
  explicit ReceiverModel(ReceiverModelConfig config);
  ~ReceiverModel();

  ReceiverModel(const ReceiverModel&) = delete;
  ReceiverModel& operator=(const ReceiverModel&) = delete;
  ReceiverModel(ReceiverModel&&) noexcept;
  ReceiverModel& operator=(ReceiverModel&&) noexcept;

  /// Register a receiver agent to track.
  void RegisterAgent(const std::string& agent_id, Position3D initial_position);

  /// Update our belief about what a receiver knows (e.g., after we sent them info).
  void RecordTransmission(const std::string& receiver_id,
                          const std::string& entity_id,
                          double confidence, double time_s);

  /// As above, also recording the position that was sent. Enables matching of
  /// observations that carry no track ID, and detection of moved objects.
  void RecordTransmission(const std::string& receiver_id,
                          const std::string& entity_id,
                          const Position3D& position, double confidence,
                          double time_s);

  /// Update a receiver's last known position.
  void UpdateAgentPosition(const std::string& agent_id, Position3D position);

  /// Estimate the novelty of sending an observation to a specific receiver.
  /// Novelty is 1 minus the receiver's (decayed) believed confidence in the
  /// entity, raised to account for the entity having moved since it was sent.
  /// An unknown receiver or entity is fully novel.
  /// @return Novelty score [0, 1]. 0 = they already know, 1 = completely new.
  double EstimateNovelty(const std::string& receiver_id,
                         const Observation& obs, double current_time_s) const;

  /// Estimate the information gain of sending an observation to a receiver.
  /// Higher than novelty — considers how much it would CHANGE their world model.
  double EstimateInformationGain(const std::string& receiver_id,
                                 const Observation& obs,
                                 double current_time_s) const;

  /// The configured novelty threshold below which sending is not worthwhile.
  double NoveltyThreshold() const;

  /// Get the current belief state for a receiver.
  const ReceiverBelief* GetBelief(const std::string& agent_id) const;

  /// Advance beliefs: forget entities whose believed confidence has decayed
  /// below the prune threshold. (Decay itself is evaluated lazily from the
  /// time each entity was last sent.) A non-increasing time is a no-op.
  void Tick(double current_time_s);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnicopilot
