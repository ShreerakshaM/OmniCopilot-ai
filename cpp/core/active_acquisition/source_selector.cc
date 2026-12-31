// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/active_acquisition/source_selector.h"

#include <algorithm>

namespace omnicopilot {

struct SourceSelector::Impl {
  SourceSelectionConfig config;
};

SourceSelector::SourceSelector(SourceSelectionConfig config)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = std::move(config);
}

SourceSelector::~SourceSelector() = default;

std::vector<std::string> SourceSelector::Select(
    const std::vector<InfoValueEstimate>& estimates) const {
  return Select(estimates, {});
}

std::vector<std::string> SourceSelector::Select(
    const std::vector<InfoValueEstimate>& estimates,
    const std::unordered_map<std::string, uint32_t>& outstanding_by_agent) const {
  const SourceSelectionConfig& cfg = impl_->config;

  uint64_t total_outstanding = 0;
  for (const auto& [agent, n] : outstanding_by_agent) total_outstanding += n;
  if (total_outstanding >= cfg.max_total_requests) return {};
  const uint64_t room = cfg.max_total_requests - total_outstanding;
  const size_t limit = static_cast<size_t>(
      std::min<uint64_t>(room, cfg.max_sources_per_query));

  // Do not rely on the caller having ranked the estimates.
  std::vector<const InfoValueEstimate*> ranked;
  ranked.reserve(estimates.size());
  for (const auto& e : estimates) ranked.push_back(&e);
  std::stable_sort(ranked.begin(), ranked.end(),
                   [](const InfoValueEstimate* a, const InfoValueEstimate* b) {
                     return a->net_value > b->net_value;
                   });

  std::vector<std::string> selected;
  for (const auto* e : ranked) {
    if (selected.size() >= limit) break;
    if (e->net_value < cfg.min_net_value) break;  // Sorted: the rest are lower.
    auto it = outstanding_by_agent.find(e->agent_id);
    if (it != outstanding_by_agent.end() &&
        it->second >= cfg.max_requests_per_agent) {
      continue;
    }
    if (std::find(selected.begin(), selected.end(), e->agent_id) !=
        selected.end()) {
      continue;
    }
    selected.push_back(e->agent_id);
  }
  return selected;
}

}  // namespace omnicopilot
