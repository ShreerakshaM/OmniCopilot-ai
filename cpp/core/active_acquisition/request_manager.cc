// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/active_acquisition/request_manager.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace omnicopilot {

struct RequestManager::Impl {
  RequestManagerConfig config;
  std::vector<InfoRequest> pending;  // Ordered by submission.
  uint64_t next_id = 1;
  uint32_t submitted_this_tick = 0;
  double latest_time_s = 0.0;

  uint32_t sent = 0;
  uint32_t fulfilled = 0;
  uint32_t timed_out = 0;
  double sum_response_time_s = 0.0;
  double sum_realized_gain = 0.0;
  uint64_t request_bytes = 0;

  void Observe(double t) {
    if (std::isfinite(t)) latest_time_s = std::max(latest_time_s, t);
  }
};

RequestManager::RequestManager(RequestManagerConfig config)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = std::move(config);
}

RequestManager::~RequestManager() = default;
RequestManager::RequestManager(RequestManager&&) noexcept = default;
RequestManager& RequestManager::operator=(RequestManager&&) noexcept = default;

std::optional<std::string> RequestManager::SubmitRequest(
    const std::string& target_agent_id, const std::string& target_entity_id,
    Position3D location, double current_time_s, double expected_gain) {
  if (!std::isfinite(current_time_s) || !std::isfinite(location.x) ||
      !std::isfinite(location.y) || !std::isfinite(location.z)) {
    return std::nullopt;
  }
  if (impl_->submitted_this_tick >= impl_->config.max_requests_per_tick) {
    return std::nullopt;
  }
  if (!target_entity_id.empty()) {
    for (const auto& r : impl_->pending) {
      if (r.target_agent_id == target_agent_id &&
          r.target_entity_id == target_entity_id) {
        return std::nullopt;
      }
    }
  }

  impl_->Observe(current_time_s);
  InfoRequest req;
  req.request_id = "req_" + std::to_string(impl_->next_id++);
  req.target_agent_id = target_agent_id;
  req.target_entity_id = target_entity_id;
  req.target_location = location;
  req.sent_time_s = current_time_s;
  req.deadline_s = current_time_s + impl_->config.request_timeout_s;
  req.expected_gain = expected_gain;

  ++impl_->submitted_this_tick;
  ++impl_->sent;
  impl_->request_bytes += impl_->config.request_size_bytes;
  impl_->pending.push_back(req);
  return req.request_id;
}

void RequestManager::RecordResponse(
    const std::string& request_id,
    const std::vector<Observation>& response_observations) {
  RecordResponse(request_id, response_observations, impl_->latest_time_s);
}

void RequestManager::RecordResponse(
    const std::string& request_id,
    const std::vector<Observation>& response_observations,
    double current_time_s) {
  auto it = std::find_if(
      impl_->pending.begin(), impl_->pending.end(),
      [&](const InfoRequest& r) { return r.request_id == request_id; });
  if (it == impl_->pending.end()) return;

  impl_->Observe(current_time_s);
  const double now = std::isfinite(current_time_s) ? current_time_s
                                                    : impl_->latest_time_s;
  ++impl_->fulfilled;
  impl_->sum_response_time_s += std::max(0.0, now - it->sent_time_s);
  if (!response_observations.empty()) {
    impl_->sum_realized_gain += it->expected_gain;
  }
  impl_->pending.erase(it);
}

void RequestManager::Tick(double current_time_s) {
  impl_->submitted_this_tick = 0;
  if (!std::isfinite(current_time_s) || current_time_s < impl_->latest_time_s) {
    return;
  }
  impl_->Observe(current_time_s);

  auto expired = std::remove_if(
      impl_->pending.begin(), impl_->pending.end(),
      [&](const InfoRequest& r) { return current_time_s >= r.deadline_s; });
  impl_->timed_out += static_cast<uint32_t>(impl_->pending.end() - expired);
  impl_->pending.erase(expired, impl_->pending.end());
}

std::vector<InfoRequest> RequestManager::GetPendingRequests() const {
  return impl_->pending;
}

RequestManager::Stats RequestManager::GetStats() const {
  Stats s;
  s.total_sent = impl_->sent;
  s.total_fulfilled = impl_->fulfilled;
  s.total_timed_out = impl_->timed_out;
  s.total_request_bytes = impl_->request_bytes;
  if (impl_->fulfilled > 0) {
    s.mean_response_time_s = impl_->sum_response_time_s / impl_->fulfilled;
    s.mean_information_gain = impl_->sum_realized_gain / impl_->fulfilled;
  }
  return s;
}

}  // namespace omnicopilot
