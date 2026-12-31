// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "cpp/core/trust/anomaly.h"

namespace omnicopilot {
namespace {

Observation Obs(const std::string& agent, double x, double y,
                ObjectClass cls = ObjectClass::kVehicle) {
  Observation o;
  o.agent_id = agent;
  o.object_class = cls;
  o.position = {x, y, 0.0};
  o.confidence = 0.9;
  o.length = 4.5;
  o.width = 2.0;
  o.height = 1.5;
  return o;
}

bool Has(const std::vector<AnomalyReport>& r, AnomalyType t) {
  for (const auto& a : r) {
    if (a.type == t) return true;
  }
  return false;
}

// ─── Physical plausibility ──────────────────────────────────────────────────

TEST(AnomalyTest, PlausibleObservationHasNoReports) {
  AnomalyDetector d;
  auto o = Obs("a", 0, 0);
  o.velocity = {15.0, 0.0, 0.0};
  EXPECT_TRUE(d.Check(o, {}).empty());
}

TEST(AnomalyTest, ImpossibleSpeedIsPhysicsViolation) {
  AnomalyDetector d;
  auto o = Obs("a", 0, 0);
  o.velocity = {200.0, 0.0, 0.0};
  auto r = d.Check(o, {});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0].type, AnomalyType::kPhysicsViolation);
  EXPECT_EQ(r[0].agent_id, "a");
  EXPECT_GT(r[0].severity, 0.5);
  EXPECT_LE(r[0].severity, 1.0);
}

TEST(AnomalyTest, SpeedCeilingDependsOnClass) {
  AnomalyDetector d;
  auto ped = Obs("a", 0, 0, ObjectClass::kPedestrian);
  ped.velocity = {20.0, 0.0, 0.0};  // 72 km/h pedestrian.
  EXPECT_TRUE(Has(d.Check(ped, {}), AnomalyType::kPhysicsViolation));
  auto car = Obs("a", 0, 0, ObjectClass::kVehicle);
  car.velocity = {20.0, 0.0, 0.0};
  EXPECT_FALSE(Has(d.Check(car, {}), AnomalyType::kPhysicsViolation));
}

TEST(AnomalyTest, NonFiniteValuesAreFlagged) {
  AnomalyDetector d;
  auto o = Obs("a", std::numeric_limits<double>::quiet_NaN(), 0);
  auto r = d.Check(o, {});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_DOUBLE_EQ(r[0].severity, 1.0);
}

TEST(AnomalyTest, ConfidenceOutOfRangeAndBadDimensionsFlagged) {
  AnomalyDetector d;
  auto o = Obs("a", 0, 0);
  o.confidence = 1.5;
  EXPECT_TRUE(Has(d.Check(o, {}), AnomalyType::kPhysicsViolation));
  auto big = Obs("a", 0, 0);
  big.length = 80.0;
  EXPECT_TRUE(Has(d.Check(big, {}), AnomalyType::kPhysicsViolation));
}

// ─── Temporal consistency ───────────────────────────────────────────────────

TrackedEntity Entity(const std::string& id, double x, double y, double t) {
  TrackedEntity e;
  e.entity_id = id;
  e.position = {x, y, 0.0};
  e.position_uncertainty_m = 0.5;
  e.last_updated_s = t;
  return e;
}

TEST(AnomalyTest, TeleportingTrackIsTemporalInconsistency) {
  AnomalyDetector d;
  auto o = Obs("a", 100.0, 0.0);
  o.track_id = "t1";
  o.timestamp_s = 1.1;  // 0.1 s after the entity update: <= 7 m + slack allowed.
  auto r = d.Check(o, {Entity("t1", 0.0, 0.0, 1.0)});
  EXPECT_TRUE(Has(r, AnomalyType::kTemporalInconsistency));
}

TEST(AnomalyTest, NormalMotionIsTemporallyConsistent) {
  AnomalyDetector d;
  auto o = Obs("a", 10.0, 0.0);
  o.track_id = "t1";
  o.timestamp_s = 2.0;  // 1 s later, 10 m away: 10 m/s.
  EXPECT_TRUE(d.Check(o, {Entity("t1", 0.0, 0.0, 1.0)}).empty());
}

TEST(AnomalyTest, NoTrackIdSkipsTemporalCheck) {
  AnomalyDetector d;
  auto o = Obs("a", 500.0, 0.0);
  o.timestamp_s = 1.1;
  EXPECT_FALSE(Has(d.Check(o, {Entity("t1", 0.0, 0.0, 1.0)}),
                   AnomalyType::kTemporalInconsistency));
}

// ─── Consensus ──────────────────────────────────────────────────────────────

TEST(AnomalyTest, AgreeingObservationPassesConsensus) {
  AnomalyDetector d;
  auto r = d.CheckConsensus(Obs("a", 10.0, 0.0),
                            {Obs("b", 10.5, 0.2), Obs("c", 9.6, -0.1)});
  EXPECT_TRUE(r.empty());
}

TEST(AnomalyTest, SpoofedPositionDeviatesFromConsensus) {
  AnomalyDetector d;
  auto r = d.CheckConsensus(Obs("evil", 15.0, 0.0),  // 5 m off.
                            {Obs("b", 10.0, 0.0), Obs("c", 10.2, 0.1)});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0].type, AnomalyType::kConsensusDeviation);
  EXPECT_EQ(r[0].agent_id, "evil");
  EXPECT_GT(r[0].severity, 0.1);
}

TEST(AnomalyTest, SeverityGrowsWithDeviation) {
  AnomalyDetector d;
  std::vector<Observation> peers = {Obs("b", 0, 0), Obs("c", 0, 0)};
  auto mild = d.CheckConsensus(Obs("x", 4.0, 0), peers);
  auto bad = d.CheckConsensus(Obs("x", 12.0, 0), peers);
  ASSERT_EQ(mild.size(), 1u);
  ASSERT_EQ(bad.size(), 1u);
  EXPECT_LT(mild[0].severity, bad[0].severity);
}

TEST(AnomalyTest, MedianResistsSingleOutlierPeer) {
  AnomalyDetector d;
  // Honest observation; one of three peers is a spoofer 50 m away.
  auto r = d.CheckConsensus(
      Obs("a", 10.0, 0.0),
      {Obs("b", 10.2, 0.0), Obs("c", 9.8, 0.0), Obs("evil", 60.0, 0.0)});
  EXPECT_TRUE(r.empty());
}

TEST(AnomalyTest, TooFewPeersMeansNoConsensusVerdict) {
  AnomalyDetector d;
  EXPECT_TRUE(d.CheckConsensus(Obs("a", 100, 0), {Obs("b", 0, 0)}).empty());
}

TEST(AnomalyTest, OwnAgentIsNotItsOwnPeer) {
  AnomalyDetector d;
  // Two "peers" are the same agent as obs, so only one independent peer remains.
  EXPECT_TRUE(d.CheckConsensus(Obs("a", 100, 0),
                               {Obs("a", 0, 0), Obs("a", 0, 0), Obs("b", 0, 0)})
                  .empty());
}

TEST(AnomalyTest, ClassDisagreementWithMajorityIsFlagged) {
  AnomalyDetector d;
  auto r = d.CheckConsensus(
      Obs("a", 10, 0, ObjectClass::kPedestrian),
      {Obs("b", 10, 0, ObjectClass::kVehicle), Obs("c", 10, 0, ObjectClass::kVehicle),
       Obs("d", 10, 0, ObjectClass::kVehicle)});
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0].type, AnomalyType::kConsensusDeviation);
}

}  // namespace
}  // namespace omnicopilot
