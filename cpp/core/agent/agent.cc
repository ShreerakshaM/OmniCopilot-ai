// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/agent/agent.h"

#include <algorithm>
#include <exception>
#include <map>

#include "cpp/core/communication/serializer.h"

namespace omnicopilot {

namespace {

/// Key under which a receiver is believed to know an observation's entity.
std::string EntityKey(const Observation& obs) {
  return obs.track_id.empty() ? obs.observation_id : obs.track_id;
}

}  // namespace

struct Agent::Impl {
  AgentConfig config;
  WorldModel world_model;
  Position3D position;
  Serializer serializer;
  ReceiverModel receivers;
  std::vector<std::string> peers;  // Registration order.
  std::vector<ChannelMessage> outgoing;
  Stats stats;
  uint64_t next_message_seq = 0;

  explicit Impl(AgentConfig cfg)
      : config(std::move(cfg)),
        // `cfg` is moved-from here; read from `config`, which is declared (and
        // therefore initialized) first.
        world_model(config.world_model_config),
        position(config.initial_position),
        receivers(config.receiver_model) {}

  void Ingest(const std::vector<ChannelMessage>& incoming, double now_s) {
    for (const auto& msg : incoming) {
      ++stats.messages_received;
      if (!msg.receiver_id.empty() && msg.receiver_id != config.agent_id) {
        ++stats.messages_ignored_misaddressed;
        continue;
      }
      std::vector<Observation> batch;
      try {
        batch = serializer.DeserializeBatch(msg.payload.data(), msg.payload.size());
      } catch (const std::exception&) {
        ++stats.messages_ignored_malformed;
        continue;
      }

      // Group by reporting agent: the world model takes one agent per call.
      std::map<std::string, std::vector<Observation>> by_agent;
      for (auto& obs : batch) {
        if (obs.agent_id == config.agent_id) continue;  // Echo of our own report.
        // The sender evidently knows what it just told us.
        receivers.RecordTransmission(msg.sender_id, EntityKey(obs), obs.position,
                                     obs.confidence, now_s);
        ++stats.observations_received;
        by_agent[obs.agent_id].push_back(std::move(obs));
      }
      for (auto& [agent, observations] : by_agent) {
        world_model.IngestObservations(observations, config.incoming_trust);
      }
    }
  }

  ChannelMessage MakeMessage(const std::string& receiver,
                             const std::vector<Observation>& observations,
                             double now_s) {
    ChannelMessage m;
    m.message_id = config.agent_id + "_msg_" + std::to_string(next_message_seq++);
    m.sender_id = config.agent_id;
    m.receiver_id = receiver;
    m.enqueue_time_s = now_s;
    m.payload = serializer.SerializeBatch(observations);
    m.size_bytes = static_cast<uint32_t>(m.payload.size());
    return m;
  }

  void Decide(const std::vector<Observation>& local, double now_s) {
    outgoing.clear();
    if (!config.share_observations || local.empty()) return;

    Prioritizer prioritizer(config.prioritization);
    const uint32_t budget = config.tx_budget_bytes_per_step;
    const uint32_t per_obs = config.bytes_per_observation;

    auto emit = [&](const std::string& receiver, const PrioritizationResult& r) {
      stats.observations_suppressed += r.suppressed.size();
      if (r.selected.empty()) return;
      std::vector<Observation> chosen;
      chosen.reserve(r.selected.size());
      for (const auto& s : r.selected) chosen.push_back(s.observation);
      outgoing.push_back(MakeMessage(receiver, chosen, now_s));
      stats.observations_sent += chosen.size();
      stats.bytes_sent += outgoing.back().size_bytes;
    };

    if (peers.empty()) {
      emit("", prioritizer.Prioritize(local, budget, per_obs));
      return;
    }
    for (const auto& peer : peers) {
      auto result = prioritizer.PrioritizeForReceiver(local, receivers, peer,
                                                      now_s, budget, per_obs);
      for (const auto& s : result.selected) {
        receivers.RecordTransmission(peer, EntityKey(s.observation),
                                     s.observation.position,
                                     s.observation.confidence, now_s);
      }
      emit(peer, result);
    }
  }
};

Agent::Agent(AgentConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

Agent::~Agent() = default;
Agent::Agent(Agent&&) noexcept = default;
Agent& Agent::operator=(Agent&&) noexcept = default;

void Agent::AddPeer(const std::string& peer_id, Position3D position) {
  if (peer_id.empty() || peer_id == impl_->config.agent_id) return;
  if (std::find(impl_->peers.begin(), impl_->peers.end(), peer_id) !=
      impl_->peers.end()) {
    return;
  }
  impl_->peers.push_back(peer_id);
  impl_->receivers.RegisterAgent(peer_id, position);
}

void Agent::Step(const std::vector<Observation>& local_observations,
                 const std::vector<ChannelMessage>& incoming_messages,
                 double current_time_s) {
  // 1. Ingest local observations.
  impl_->world_model.IngestObservations(local_observations, 1.0);

  // 2. Ingest cooperative observations from peers.
  impl_->Ingest(incoming_messages, current_time_s);

  // 3. Advance the world model and our beliefs about the peers.
  impl_->world_model.Tick(current_time_s);
  impl_->receivers.Tick(current_time_s);

  // 4. Decide what to share.
  impl_->Decide(local_observations, current_time_s);
}

std::vector<ChannelMessage> Agent::GetOutgoingMessages() const {
  return impl_->outgoing;
}

Agent::Stats Agent::GetStats() const { return impl_->stats; }

const WorldModel& Agent::GetWorldModel() const {
  return impl_->world_model;
}

Position3D Agent::GetPosition() const { return impl_->position; }

void Agent::SetPosition(Position3D position) { impl_->position = position; }

const std::string& Agent::GetId() const { return impl_->config.agent_id; }

}  // namespace omnicopilot
