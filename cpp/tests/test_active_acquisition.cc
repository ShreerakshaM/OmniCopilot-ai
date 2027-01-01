// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cmath>

#include "cpp/core/active_acquisition/info_value.h"
#include "cpp/core/active_acquisition/request_manager.h"
#include "cpp/core/active_acquisition/source_selector.h"

namespace omnicopilot {
namespace {

TrackedEntity Target(double confidence, double sigma, bool critical = false) {
  TrackedEntity e;
  e.entity_id = "e1";
  e.position = {50.0, 0.0, 0.0};
  e.confidence = confidence;
  e.position_uncertainty_m = sigma;
  e.is_safety_critical = critical;
  return e;
}

// ─── InfoValueEstimator ─────────────────────────────────────────────────────

TEST(InfoValueTest, CloserTrustedAgentRanksFirst) {
  InfoValueEstimator est;
  auto r = est.Estimate(Target(0.3, 4.0), {"far", "near"},
                        {Position3D{140, 0, 0}, Position3D{60, 0, 0}}, {0.9, 0.9});
  ASSERT_EQ(r.size(), 2u);
  EXPECT_EQ(r[0].agent_id, "near");
  EXPECT_GT(r[0].net_value, r[1].net_value);
}

TEST(InfoValueTest, LowTrustLowersGain) {
  InfoValueEstimator est;
  auto r = est.Estimate(Target(0.3, 4.0), {"honest", "suspect"},
                        {Position3D{60, 0, 0}, Position3D{60, 0, 0}}, {0.9, 0.1});
  ASSERT_EQ(r.size(), 2u);
  EXPECT_EQ(r[0].agent_id, "honest");
  EXPECT_GT(r[0].expected_information_gain, 5.0 * r[1].expected_information_gain);
}

TEST(InfoValueTest, ConfidentPreciseEntityNeedsLittle) {
  InfoValueEstimator est;
  auto sure = est.Estimate(Target(0.99, 0.2), {"a"}, {Position3D{55, 0, 0}}, {0.9});
  auto unsure = est.Estimate(Target(0.3, 4.0), {"a"}, {Position3D{55, 0, 0}}, {0.9});
  EXPECT_LT(sure[0].expected_information_gain, 0.1);
  EXPECT_GT(unsure[0].expected_information_gain, sure[0].expected_information_gain);
}

TEST(InfoValueTest, OutOfRangeAgentGainsNothing) {
  InfoValueEstimator est;
  auto r = est.Estimate(Target(0.3, 4.0), {"a"}, {Position3D{500, 0, 0}}, {1.0});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_DOUBLE_EQ(r[0].expected_information_gain, 0.0);
  EXPECT_LT(r[0].net_value, 0.0);  // Costs something, gains nothing.
}

TEST(InfoValueTest, SafetyCriticalTargetsAreWorthMore) {
  InfoValueEstimator est;
  auto plain = est.Estimate(Target(0.6, 1.0, false), {"a"}, {Position3D{55, 0, 0}}, {0.9});
  auto crit = est.Estimate(Target(0.6, 1.0, true), {"a"}, {Position3D{55, 0, 0}}, {0.9});
  EXPECT_GT(crit[0].expected_information_gain, plain[0].expected_information_gain);
}

TEST(InfoValueTest, GainStaysInUnitInterval) {
  InfoValueEstimator est;
  auto r = est.Estimate(Target(0.0, 100.0, true), {"a"}, {Position3D{50, 0, 0}}, {5.0});
  EXPECT_LE(r[0].expected_information_gain, 1.0);
  EXPECT_GE(r[0].expected_information_gain, 0.0);
}

TEST(InfoValueTest, MismatchedInputsReturnEmpty) {
  InfoValueEstimator est;
  EXPECT_TRUE(est.Estimate(Target(0.3, 4.0), {"a", "b"}, {Position3D{}}, {0.9}).empty());
}

// ─── SourceSelector ─────────────────────────────────────────────────────────

InfoValueEstimate Est(const std::string& id, double net) {
  InfoValueEstimate e;
  e.agent_id = id;
  e.net_value = net;
  return e;
}

TEST(SourceSelectorTest, PicksBestAboveThreshold) {
  SourceSelectionConfig cfg;
  cfg.min_net_value = 0.2;
  SourceSelector sel(cfg);
  auto r = sel.Select({Est("low", 0.1), Est("best", 0.6), Est("mid", 0.4)});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0], "best");
}

TEST(SourceSelectorTest, NothingWorthwhileSelectsNothing) {
  SourceSelector sel(SourceSelectionConfig{});
  EXPECT_TRUE(sel.Select({Est("a", 0.05), Est("b", 0.19)}).empty());
  EXPECT_TRUE(sel.Select({}).empty());
}

TEST(SourceSelectorTest, MultipleSourcesWhenConfigured) {
  SourceSelectionConfig cfg;
  cfg.max_sources_per_query = 2;
  SourceSelector sel(cfg);
  auto r = sel.Select({Est("a", 0.5), Est("b", 0.4), Est("c", 0.3)});
  ASSERT_EQ(r.size(), 2u);
  EXPECT_EQ(r[0], "a");
  EXPECT_EQ(r[1], "b");
}

TEST(SourceSelectorTest, SkipsAgentsAtPerAgentLimit) {
  SourceSelectionConfig cfg;
  cfg.max_requests_per_agent = 2;
  SourceSelector sel(cfg);
  auto r = sel.Select({Est("busy", 0.9), Est("free", 0.5)}, {{"busy", 2}});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0], "free");
}

TEST(SourceSelectorTest, RespectsTotalOutstandingLimit) {
  SourceSelectionConfig cfg;
  cfg.max_total_requests = 3;
  SourceSelector sel(cfg);
  EXPECT_TRUE(sel.Select({Est("a", 0.9)}, {{"x", 2}, {"y", 1}}).empty());
  EXPECT_EQ(sel.Select({Est("a", 0.9)}, {{"x", 2}}).size(), 1u);
}

TEST(SourceSelectorTest, DoesNotRequireRankedInput) {
  SourceSelector sel(SourceSelectionConfig{});
  auto r = sel.Select({Est("a", 0.3), Est("b", 0.9)});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0], "b");
}

// ─── RequestManager ─────────────────────────────────────────────────────────

Observation AnObs() {
  Observation o;
  o.confidence = 0.9;
  return o;
}

TEST(RequestManagerTest, SubmitCreatesPendingRequest) {
  RequestManager rm(RequestManagerConfig{});
  auto id = rm.SubmitRequest("B", "e1", Position3D{1, 2, 0}, 10.0, 0.4);
  ASSERT_TRUE(id.has_value());
  auto pending = rm.GetPendingRequests();
  ASSERT_EQ(pending.size(), 1u);
  EXPECT_EQ(pending[0].request_id, *id);
  EXPECT_EQ(pending[0].target_agent_id, "B");
  EXPECT_DOUBLE_EQ(pending[0].deadline_s, 10.0 + RequestManagerConfig{}.request_timeout_s);
  EXPECT_EQ(rm.GetStats().total_sent, 1u);
  EXPECT_EQ(rm.GetStats().total_request_bytes, RequestManagerConfig{}.request_size_bytes);
}

TEST(RequestManagerTest, IdsAreUnique) {
  RequestManagerConfig cfg;
  cfg.max_requests_per_tick = 10;
  RequestManager rm(cfg);
  auto a = rm.SubmitRequest("B", "e1", Position3D{}, 0.0, 0.1);
  auto b = rm.SubmitRequest("B", "e2", Position3D{}, 0.0, 0.1);
  ASSERT_TRUE(a && b);
  EXPECT_NE(*a, *b);
}

TEST(RequestManagerTest, PerTickLimitResetsOnTick) {
  RequestManagerConfig cfg;
  cfg.max_requests_per_tick = 2;
  RequestManager rm(cfg);
  EXPECT_TRUE(rm.SubmitRequest("B", "e1", Position3D{}, 0.0, 0.1));
  EXPECT_TRUE(rm.SubmitRequest("B", "e2", Position3D{}, 0.0, 0.1));
  EXPECT_FALSE(rm.SubmitRequest("B", "e3", Position3D{}, 0.0, 0.1));
  rm.Tick(0.1);
  EXPECT_TRUE(rm.SubmitRequest("B", "e3", Position3D{}, 0.1, 0.1));
}

TEST(RequestManagerTest, DuplicatePendingRequestRejected) {
  RequestManager rm(RequestManagerConfig{});
  EXPECT_TRUE(rm.SubmitRequest("B", "e1", Position3D{}, 0.0, 0.1));
  rm.Tick(0.1);
  EXPECT_FALSE(rm.SubmitRequest("B", "e1", Position3D{}, 0.1, 0.1));
  EXPECT_TRUE(rm.SubmitRequest("C", "e1", Position3D{}, 0.1, 0.1));
}

TEST(RequestManagerTest, RejectsNonFiniteInput) {
  RequestManager rm(RequestManagerConfig{});
  EXPECT_FALSE(rm.SubmitRequest("B", "e1", Position3D{std::nan(""), 0, 0}, 0.0, 0.1));
  EXPECT_FALSE(rm.SubmitRequest("B", "e1", Position3D{}, std::nan(""), 0.1));
  EXPECT_EQ(rm.GetStats().total_sent, 0u);
}

TEST(RequestManagerTest, ResponseFulfilsRequestAndUpdatesStats) {
  RequestManager rm(RequestManagerConfig{});
  auto id = rm.SubmitRequest("B", "e1", Position3D{}, 1.0, 0.5);
  ASSERT_TRUE(id);
  rm.RecordResponse(*id, {AnObs()}, 1.3);
  EXPECT_TRUE(rm.GetPendingRequests().empty());
  auto s = rm.GetStats();
  EXPECT_EQ(s.total_fulfilled, 1u);
  EXPECT_NEAR(s.mean_response_time_s, 0.3, 1e-9);
  EXPECT_NEAR(s.mean_information_gain, 0.5, 1e-9);
}

TEST(RequestManagerTest, EmptyResponseClosesRequestWithZeroGain) {
  RequestManager rm(RequestManagerConfig{});
  auto id = rm.SubmitRequest("B", "e1", Position3D{}, 1.0, 0.5);
  rm.RecordResponse(*id, {}, 1.2);
  EXPECT_EQ(rm.GetStats().total_fulfilled, 1u);
  EXPECT_DOUBLE_EQ(rm.GetStats().mean_information_gain, 0.0);
}

TEST(RequestManagerTest, UnknownAndRepeatedResponsesAreIgnored) {
  RequestManager rm(RequestManagerConfig{});
  auto id = rm.SubmitRequest("B", "e1", Position3D{}, 1.0, 0.5);
  rm.RecordResponse("nope", {AnObs()}, 1.1);
  EXPECT_EQ(rm.GetStats().total_fulfilled, 0u);
  rm.RecordResponse(*id, {AnObs()}, 1.1);
  rm.RecordResponse(*id, {AnObs()}, 1.2);
  EXPECT_EQ(rm.GetStats().total_fulfilled, 1u);
}

TEST(RequestManagerTest, TimeoutExpiresRequest) {
  RequestManagerConfig cfg;
  cfg.request_timeout_s = 1.0;
  RequestManager rm(cfg);
  auto id = rm.SubmitRequest("B", "e1", Position3D{}, 0.0, 0.5);
  rm.Tick(0.9);
  EXPECT_EQ(rm.GetPendingRequests().size(), 1u);
  rm.Tick(1.0);
  EXPECT_TRUE(rm.GetPendingRequests().empty());
  EXPECT_EQ(rm.GetStats().total_timed_out, 1u);
  rm.RecordResponse(*id, {AnObs()}, 1.1);  // Late reply is ignored.
  EXPECT_EQ(rm.GetStats().total_fulfilled, 0u);
}

TEST(RequestManagerTest, BackwardsTickDoesNotExpire) {
  RequestManager rm(RequestManagerConfig{});
  rm.SubmitRequest("B", "e1", Position3D{}, 5.0, 0.5);
  rm.Tick(0.0);
  EXPECT_EQ(rm.GetPendingRequests().size(), 1u);
}

}  // namespace
}  // namespace omnicopilot
