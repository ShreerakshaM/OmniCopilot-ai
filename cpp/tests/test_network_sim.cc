// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "cpp/sim/network_sim.h"

namespace omnicopilot {
namespace {

ChannelConfig Clean() {
  ChannelConfig c;
  c.packet_loss_rate = 0.0;
  c.latency_jitter_ms = 0.0;
  c.base_latency_ms = 10.0;
  c.max_bandwidth_bps = 1e9;
  return c;
}

ChannelMessage Msg(const std::string& from, const std::string& to, double t = 0.0) {
  ChannelMessage m;
  m.message_id = from + "->" + to;
  m.sender_id = from;
  m.receiver_id = to;
  m.size_bytes = 100;
  m.enqueue_time_s = t;
  return m;
}

const std::vector<ChannelMessage>* For(
    const std::vector<std::pair<std::string, std::vector<ChannelMessage>>>& d,
    const std::string& id) {
  for (const auto& [rid, msgs] : d) {
    if (rid == id) return &msgs;
  }
  return nullptr;
}

TEST(NetworkSimTest, UnicastIsDeliveredToReceiverAfterLatency) {
  NetworkSimulator net(Clean());
  net.RegisterAgent("A");
  net.RegisterAgent("B");
  EXPECT_TRUE(net.Send(Msg("A", "B")));
  EXPECT_TRUE(net.Tick(0.005).empty());  // Not due yet (10 ms latency).
  auto delivered = net.Tick(0.02);
  ASSERT_EQ(delivered.size(), 1u);
  EXPECT_EQ(delivered[0].first, "B");
  ASSERT_EQ(delivered[0].second.size(), 1u);
  EXPECT_EQ(delivered[0].second[0].sender_id, "A");
}

TEST(NetworkSimTest, UnregisteredOrSelfSendsFail) {
  NetworkSimulator net(Clean());
  net.RegisterAgent("A");
  net.RegisterAgent("B");
  EXPECT_FALSE(net.Send(Msg("ghost", "B")));
  EXPECT_FALSE(net.Send(Msg("A", "ghost")));
  EXPECT_FALSE(net.Send(Msg("A", "A")));
}

TEST(NetworkSimTest, BroadcastReachesEveryoneElseAddressedIndividually) {
  NetworkSimulator net(Clean());
  for (auto id : {"A", "B", "C"}) net.RegisterAgent(id);
  EXPECT_TRUE(net.Send(Msg("A", "")));
  auto delivered = net.Tick(1.0);
  ASSERT_EQ(delivered.size(), 2u);
  EXPECT_EQ(delivered[0].first, "B");  // Ordered by receiver id.
  EXPECT_EQ(delivered[1].first, "C");
  EXPECT_EQ(For(delivered, "B")->at(0).receiver_id, "B");
  EXPECT_EQ(For(delivered, "C")->at(0).receiver_id, "C");
  EXPECT_EQ(For(delivered, "A"), nullptr);  // No echo to the sender.
}

TEST(NetworkSimTest, BroadcastWithNoPeersFails) {
  NetworkSimulator net(Clean());
  net.RegisterAgent("A");
  EXPECT_FALSE(net.Send(Msg("A", "")));
}

TEST(NetworkSimTest, ChannelsAreIndependentPerPair) {
  ChannelConfig cfg = Clean();
  cfg.max_queue_depth = 1;
  NetworkSimulator net(cfg);
  for (auto id : {"A", "B", "C"}) net.RegisterAgent(id);
  EXPECT_TRUE(net.Send(Msg("A", "B")));
  EXPECT_FALSE(net.Send(Msg("A", "B")));  // A->B queue full...
  EXPECT_TRUE(net.Send(Msg("A", "C")));   // ...but A->C is a separate channel.
  EXPECT_TRUE(net.Send(Msg("B", "A")));   // And so is the reverse direction.
}

TEST(NetworkSimTest, GlobalConditionsApplyToExistingAndNewChannels) {
  NetworkSimulator net(Clean());
  for (auto id : {"A", "B", "C"}) net.RegisterAgent(id);
  EXPECT_TRUE(net.Send(Msg("A", "B")));  // Creates A->B before the override.
  net.SetGlobalConditions(1.0, 10.0, 1e9);  // 100% loss.
  EXPECT_FALSE(net.Send(Msg("A", "B")));    // Existing channel affected.
  EXPECT_FALSE(net.Send(Msg("A", "C")));    // New channel affected too.
}

TEST(NetworkSimTest, TotalStatsAggregateAcrossChannels) {
  NetworkSimulator net(Clean());
  for (auto id : {"A", "B", "C"}) net.RegisterAgent(id);
  net.Send(Msg("A", "B"));
  net.Send(Msg("A", "C"));
  net.Tick(1.0);
  auto s = net.GetTotalStats();
  EXPECT_EQ(s.total_enqueued, 2u);
  EXPECT_EQ(s.total_delivered, 2u);
  EXPECT_EQ(s.total_bytes_transmitted, 200u);
  EXPECT_NEAR(s.mean_latency_ms, 10.0, 1e-6);
}

}  // namespace
}  // namespace omnicopilot
