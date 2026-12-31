// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// Agent — The main agent runtime that ties all components together.
// One Agent instance per simulated vehicle/robot.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cpp/core/communication/channel.h"
#include "cpp/core/communication/prioritizer.h"
#include "cpp/core/communication/receiver_model.h"
#include "cpp/core/world_model/entity.h"
#include "cpp/core/world_model/world_model.h"

namespace omnicopilot {

/// Agent configuration.
struct AgentConfig {
  std::string agent_id;
  Position3D initial_position;
  WorldModelConfig world_model_config;
  ChannelConfig channel_config;

  /// Communication policy: weights for the hand-designed prioritizer and the
  /// receiver belief model used when peers are registered.
  PrioritizationWeights prioritization;
  ReceiverModelConfig receiver_model;

  /// Transmit budget per Step, per destination (a broadcast counts as one).
  uint32_t tx_budget_bytes_per_step = 4096;
  /// Planning estimate of one serialized observation.
  uint32_t bytes_per_observation = 256;

  /// Prior trust given to observations received from peers (the world model
  /// blends this with its adaptive per-agent trust).
  double incoming_trust = 0.7;

  /// If false the agent only listens: it never produces outgoing messages.
  bool share_observations = true;
};

/// The main agent runtime — observe, fuse, decide, communicate loop.
///
/// Each agent:
/// 1. Receives local observations (from perception model).
/// 2. Receives cooperative messages (from other agents via channel).
/// 3. Fuses all observations into its world model.
/// 4. Decides what to communicate (prioritizer or learned policy).
/// 5. Transmits selected observations via channel.
/// 6. Optionally requests information (active acquisition).
class Agent {
 public:
  explicit Agent(AgentConfig config);
  ~Agent();

  Agent(const Agent&) = delete;
  Agent& operator=(const Agent&) = delete;
  Agent(Agent&&) noexcept;
  Agent& operator=(Agent&&) noexcept;

  /// Register a peer this agent communicates with. With at least one peer the
  /// agent sends a receiver-aware message to each peer (suppressing what that
  /// peer is believed to know); with none it broadcasts. Re-registering is a no-op.
  void AddPeer(const std::string& peer_id, Position3D position);

  /// Process one simulation step.
  ///  1. Local observations are fused.
  ///  2. Incoming messages are deserialized and fused. Messages addressed to
  ///     another agent, echoes of this agent's own observations, and malformed
  ///     payloads are ignored (counted in GetStats()).
  ///  3. The world model advances to `current_time_s`.
  ///  4. The outgoing messages for this step are recomputed from this step's
  ///     LOCAL observations only (peers' observations are not relayed).
  /// @param local_observations Observations from this agent's perception.
  /// @param incoming_messages Messages received from other agents.
  /// @param current_time_s Current simulation time.
  void Step(const std::vector<Observation>& local_observations,
            const std::vector<ChannelMessage>& incoming_messages,
            double current_time_s);

  /// Counters for diagnosing the communication path.
  struct Stats {
    uint64_t messages_received = 0;
    uint64_t messages_ignored_misaddressed = 0;
    uint64_t messages_ignored_malformed = 0;
    uint64_t observations_received = 0;
    uint64_t observations_sent = 0;
    uint64_t observations_suppressed = 0;
    uint64_t bytes_sent = 0;
  };
  Stats GetStats() const;

  /// Get messages this agent wants to transmit (output of communication policy).
  std::vector<ChannelMessage> GetOutgoingMessages() const;

  /// Get the agent's current world model (read-only).
  const WorldModel& GetWorldModel() const;

  /// Get the agent's current position.
  Position3D GetPosition() const;

  /// Update the agent's position (called by simulation).
  void SetPosition(Position3D position);

  /// Get the agent's ID.
  const std::string& GetId() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnicopilot
