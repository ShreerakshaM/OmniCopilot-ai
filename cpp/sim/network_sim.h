// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// NetworkSim — Multi-agent network simulation.
// Manages channels between all agent pairs.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "cpp/core/communication/channel.h"

namespace omnicopilot {

/// Network simulation managing all inter-agent channels.
class NetworkSimulator {
 public:
  explicit NetworkSimulator(ChannelConfig default_config);
  ~NetworkSimulator();

  /// Register an agent in the network.
  void RegisterAgent(const std::string& agent_id);

  /// Send a message from `sender_id` to `receiver_id`, or to every other
  /// registered agent when `receiver_id` is empty (broadcast). Each directed
  /// pair has its own channel, created on first use.
  /// @return true if at least one targeted channel accepted the message. False
  ///         for an unregistered sender/receiver, a message to oneself, a
  ///         broadcast with no peers, or when every targeted channel dropped it.
  bool Send(const ChannelMessage& message);

  /// Advance time — deliver messages whose time has come.
  /// @return (receiver id, delivered messages) for every receiver that got
  ///         something, ordered by receiver id (deterministic).
  std::vector<std::pair<std::string, std::vector<ChannelMessage>>> Tick(
      double current_time_s);

  /// Set global network conditions (affects all existing and future channels).
  void SetGlobalConditions(double loss_rate, double latency_ms, double bandwidth_bps);

  /// Override the conditions of ONE directed link (e.g. from a V2XLinkModel, as
  /// distance and density change). Creates the channel if needed. No-op if either
  /// agent is unregistered.
  void SetLinkConditions(const std::string& sender_id, const std::string& receiver_id,
                         double loss_rate, double latency_ms, double bandwidth_bps);

  /// Aggregate statistics over every channel.
  Channel::Stats GetTotalStats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace omnicopilot
