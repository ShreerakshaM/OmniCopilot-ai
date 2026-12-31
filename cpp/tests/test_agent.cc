// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "cpp/core/agent/agent.h"
#include "cpp/core/communication/serializer.h"

namespace omnicopilot {
namespace {

AgentConfig Cfg(const std::string& id, double x = 0.0) {
  AgentConfig c;
  c.agent_id = id;
  c.initial_position = {x, 0.0, 0.0};
  return c;
}

Observation Obs(const std::string& agent, const std::string& id, double x, double y,
                double conf = 0.9) {
  Observation o;
  o.observation_id = id;
  o.agent_id = agent;
  o.object_class = ObjectClass::kVehicle;
  o.position = {x, y, 0.0};
  o.confidence = conf;
  o.timestamp_s = 1.0;
  return o;
}

TEST(AgentTest, ConstructionKeepsConfiguredPositionAndId) {
  // Regression: Impl once read the moved-from config when initializing members.
  Agent a(Cfg("A", 12.5));
  EXPECT_EQ(a.GetId(), "A");
  EXPECT_DOUBLE_EQ(a.GetPosition().x, 12.5);
}

TEST(AgentTest, BroadcastsLocalObservationsWhenNoPeers) {
  Agent a(Cfg("A"));
  a.Step({Obs("A", "o1", 10, 0), Obs("A", "o2", 20, 0)}, {}, 1.0);
  auto out = a.GetOutgoingMessages();
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].sender_id, "A");
  EXPECT_TRUE(out[0].receiver_id.empty());
  EXPECT_EQ(out[0].size_bytes, out[0].payload.size());
  Serializer ser;
  EXPECT_EQ(ser.DeserializeBatch(out[0].payload.data(), out[0].payload.size()).size(), 2u);
  EXPECT_EQ(a.GetStats().observations_sent, 2u);
}

TEST(AgentTest, ShareDisabledProducesNoMessages) {
  auto cfg = Cfg("A");
  cfg.share_observations = false;
  Agent a(cfg);
  a.Step({Obs("A", "o1", 10, 0)}, {}, 1.0);
  EXPECT_TRUE(a.GetOutgoingMessages().empty());
}

TEST(AgentTest, BudgetLimitsHowManyObservationsAreSent) {
  auto cfg = Cfg("A");
  cfg.tx_budget_bytes_per_step = 2 * cfg.bytes_per_observation;
  Agent a(cfg);
  std::vector<Observation> local;
  for (int i = 0; i < 6; ++i) local.push_back(Obs("A", "o" + std::to_string(i), 10.0 * i, 0));
  a.Step(local, {}, 1.0);
  EXPECT_EQ(a.GetStats().observations_sent, 2u);
  EXPECT_EQ(a.GetStats().observations_suppressed, 4u);
}

TEST(AgentTest, ReceiverAwareSuppressesRepeatsToTheSamePeer) {
  Agent a(Cfg("A"));
  a.AddPeer("B", {50, 0, 0});
  std::vector<Observation> local = {Obs("A", "o1", 10, 0)};
  a.Step(local, {}, 1.0);
  ASSERT_EQ(a.GetOutgoingMessages().size(), 1u);
  EXPECT_EQ(a.GetOutgoingMessages()[0].receiver_id, "B");
  // Same object again a moment later: B is believed to know it already.
  a.Step(local, {}, 1.1);
  EXPECT_TRUE(a.GetOutgoingMessages().empty());
  // Much later the belief has decayed and an update is worthwhile again.
  a.Step(local, {}, 30.0);
  EXPECT_EQ(a.GetOutgoingMessages().size(), 1u);
}

TEST(AgentTest, SendsSeparateMessagePerPeer) {
  Agent a(Cfg("A"));
  a.AddPeer("B", {50, 0, 0});
  a.AddPeer("C", {-50, 0, 0});
  a.AddPeer("B", {50, 0, 0});  // Duplicate registration is a no-op.
  a.AddPeer("A", {0, 0, 0});   // Cannot peer with itself.
  a.Step({Obs("A", "o1", 10, 0)}, {}, 1.0);
  auto out = a.GetOutgoingMessages();
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].receiver_id, "B");
  EXPECT_EQ(out[1].receiver_id, "C");
  EXPECT_NE(out[0].message_id, out[1].message_id);
}

TEST(AgentTest, IncomingObservationsAreFusedIntoWorldModel) {
  Agent a(Cfg("A"));
  Agent b(Cfg("B"));
  b.Step({Obs("B", "b1", 100, 100)}, {}, 1.0);
  auto out = b.GetOutgoingMessages();
  ASSERT_EQ(out.size(), 1u);
  a.Step({}, {out[0]}, 1.0);
  EXPECT_EQ(a.GetStats().messages_received, 1u);
  EXPECT_EQ(a.GetStats().observations_received, 1u);
  EXPECT_GE(a.GetWorldModel().GetStats().total_entities, 1u);
}

TEST(AgentTest, DoesNotRelayPeerObservations) {
  Agent a(Cfg("A"));
  Agent b(Cfg("B"));
  b.Step({Obs("B", "b1", 100, 100)}, {}, 1.0);
  a.Step({}, {b.GetOutgoingMessages()[0]}, 1.0);
  EXPECT_TRUE(a.GetOutgoingMessages().empty());  // Only LOCAL observations are shared.
}

TEST(AgentTest, MisaddressedAndMalformedMessagesAreIgnored) {
  Agent a(Cfg("A"));
  ChannelMessage wrong;
  wrong.sender_id = "B";
  wrong.receiver_id = "C";
  wrong.payload = Serializer().SerializeBatch({Obs("B", "b1", 1, 1)});
  ChannelMessage garbage;
  garbage.sender_id = "B";
  garbage.receiver_id = "A";
  garbage.payload = {1, 2, 3};
  ChannelMessage empty;
  empty.sender_id = "B";
  empty.receiver_id = "A";
  a.Step({}, {wrong, garbage, empty}, 1.0);
  auto s = a.GetStats();
  EXPECT_EQ(s.messages_received, 3u);
  EXPECT_EQ(s.messages_ignored_misaddressed, 1u);
  EXPECT_EQ(s.messages_ignored_malformed, 2u);
  EXPECT_EQ(s.observations_received, 0u);
}

TEST(AgentTest, EchoOfOwnObservationsIsIgnored) {
  Agent a(Cfg("A"));
  a.Step({Obs("A", "o1", 10, 0)}, {}, 1.0);
  auto mine = a.GetOutgoingMessages()[0];
  a.Step({}, {mine}, 1.1);
  EXPECT_EQ(a.GetStats().observations_received, 0u);
}

}  // namespace
}  // namespace omnicopilot
