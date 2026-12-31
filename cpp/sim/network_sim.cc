// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/sim/network_sim.h"

#include <map>
#include <set>
#include <utility>

namespace omnicopilot {

struct NetworkSimulator::Impl {
  ChannelConfig default_config;
  std::set<std::string> agents;
  // Directed channels keyed by (sender, receiver). std::map keeps Tick order stable.
  std::map<std::pair<std::string, std::string>, std::unique_ptr<Channel>> channels;

  bool has_global_conditions = false;
  double global_loss = 0.0;
  double global_latency_ms = 0.0;
  double global_bandwidth_bps = 0.0;

  Channel& ChannelFor(const std::string& from, const std::string& to) {
    auto key = std::make_pair(from, to);
    auto it = channels.find(key);
    if (it == channels.end()) {
      auto ch = std::make_unique<Channel>(default_config);
      if (has_global_conditions) {
        ch->SetConditions(global_loss, global_latency_ms, global_bandwidth_bps);
      }
      it = channels.emplace(std::move(key), std::move(ch)).first;
    }
    return *it->second;
  }
};

NetworkSimulator::NetworkSimulator(ChannelConfig default_config)
    : impl_(std::make_unique<Impl>()) {
  impl_->default_config = std::move(default_config);
}

NetworkSimulator::~NetworkSimulator() = default;

void NetworkSimulator::RegisterAgent(const std::string& agent_id) {
  impl_->agents.insert(agent_id);
}

bool NetworkSimulator::Send(const ChannelMessage& message) {
  if (impl_->agents.count(message.sender_id) == 0) return false;

  std::vector<std::string> targets;
  if (message.receiver_id.empty()) {
    for (const auto& a : impl_->agents) {
      if (a != message.sender_id) targets.push_back(a);
    }
  } else if (message.receiver_id != message.sender_id &&
             impl_->agents.count(message.receiver_id) > 0) {
    targets.push_back(message.receiver_id);
  }

  bool accepted_any = false;
  for (const auto& target : targets) {
    ChannelMessage copy = message;
    copy.receiver_id = target;  // Broadcast copies are addressed individually.
    accepted_any |=
        impl_->ChannelFor(message.sender_id, target).Enqueue(std::move(copy));
  }
  return accepted_any;
}

std::vector<std::pair<std::string, std::vector<ChannelMessage>>>
NetworkSimulator::Tick(double current_time_s) {
  std::map<std::string, std::vector<ChannelMessage>> by_receiver;
  for (auto& [key, channel] : impl_->channels) {
    auto delivered = channel->Tick(current_time_s);
    auto& bucket = by_receiver[key.second];
    for (auto& m : delivered) bucket.push_back(std::move(m));
  }

  std::vector<std::pair<std::string, std::vector<ChannelMessage>>> out;
  for (auto& [receiver, msgs] : by_receiver) {
    if (!msgs.empty()) out.emplace_back(receiver, std::move(msgs));
  }
  return out;
}

void NetworkSimulator::SetGlobalConditions(double loss_rate, double latency_ms,
                                           double bandwidth_bps) {
  impl_->has_global_conditions = true;
  impl_->global_loss = loss_rate;
  impl_->global_latency_ms = latency_ms;
  impl_->global_bandwidth_bps = bandwidth_bps;
  for (auto& [key, channel] : impl_->channels) {
    channel->SetConditions(loss_rate, latency_ms, bandwidth_bps);
  }
}

void NetworkSimulator::SetLinkConditions(const std::string& sender_id,
                                         const std::string& receiver_id,
                                         double loss_rate, double latency_ms,
                                         double bandwidth_bps) {
  if (sender_id == receiver_id || impl_->agents.count(sender_id) == 0 ||
      impl_->agents.count(receiver_id) == 0) {
    return;
  }
  impl_->ChannelFor(sender_id, receiver_id).SetConditions(loss_rate, latency_ms, bandwidth_bps);
}

Channel::Stats NetworkSimulator::GetTotalStats() const {
  Channel::Stats total;
  double latency_sum_ms = 0.0;
  for (const auto& [key, channel] : impl_->channels) {
    const auto s = channel->GetStats();
    total.total_enqueued += s.total_enqueued;
    total.total_delivered += s.total_delivered;
    total.total_dropped_loss += s.total_dropped_loss;
    total.total_dropped_queue += s.total_dropped_queue;
    total.total_bytes_transmitted += s.total_bytes_transmitted;
    latency_sum_ms += s.mean_latency_ms * static_cast<double>(s.total_delivered);
  }
  if (total.total_delivered > 0) {
    total.mean_latency_ms = latency_sum_ms / static_cast<double>(total.total_delivered);
  }
  return total;
}

}  // namespace omnicopilot
