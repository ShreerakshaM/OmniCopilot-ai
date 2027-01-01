// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cmath>

#include "cpp/core/communication/v2x_model.h"
#include "cpp/sim/network_sim.h"

namespace omnicopilot {
namespace {

TEST(V2XModelTest, PathLossGrowsWithDistanceAndClampsBelowOneMeter) {
  V2XLinkModel m;
  EXPECT_NEAR(m.PathLossDb(1.0), 47.9, 1e-9);
  EXPECT_DOUBLE_EQ(m.PathLossDb(0.1), m.PathLossDb(1.0));
  EXPECT_LT(m.PathLossDb(10.0), m.PathLossDb(100.0));
  // 10x distance adds 10 * exponent dB.
  EXPECT_NEAR(m.PathLossDb(100.0) - m.PathLossDb(10.0), 27.0, 1e-9);
}

TEST(V2XModelTest, FrameErrorRateGoesFromNegligibleToCertain) {
  V2XLinkModel m;
  EXPECT_LT(m.FrameErrorRate(20.0), 0.001);
  EXPECT_GT(m.FrameErrorRate(1500.0), 0.999);
  double prev = -1.0;
  for (double d : {50.0, 150.0, 250.0, 400.0, 800.0}) {
    const double f = m.FrameErrorRate(d);
    EXPECT_GE(f, prev);  // Monotonic non-decreasing.
    prev = f;
  }
}

TEST(V2XModelTest, FiftyPercentFrameLossAtTheThresholdRange) {
  V2XConfig cfg;
  V2XLinkModel m(cfg);
  // Range where mean SNR == threshold: PL = tx - noise - thr.
  const double pl = cfg.tx_power_dbm - cfg.noise_floor_dbm - cfg.sinr_threshold_db;
  const double d = std::pow(10.0, (pl - cfg.ref_loss_db) / (10.0 * cfg.path_loss_exponent));
  EXPECT_NEAR(m.FrameErrorRate(d), 0.5, 1e-6);
  EXPECT_GT(d, 150.0);  // Plausible V2V range (a few hundred metres).
  EXPECT_LT(d, 500.0);
}

TEST(V2XModelTest, CollisionsNeedCompanyAndActivity) {
  V2XLinkModel m;
  EXPECT_DOUBLE_EQ(m.CollisionProbability(1, 1.0), 0.0);
  EXPECT_DOUBLE_EQ(m.CollisionProbability(20, 0.0), 0.0);
  double prev = 0.0;
  for (uint32_t n : {2u, 5u, 10u, 20u, 50u}) {
    const double p = m.CollisionProbability(n, 1.0);
    EXPECT_GT(p, prev);
    EXPECT_LE(p, 1.0);
    prev = p;
  }
  EXPECT_LT(m.CollisionProbability(10, 0.1), m.CollisionProbability(10, 1.0));
}

TEST(V2XModelTest, FragmentCountRoundsUp) {
  V2XLinkModel m;  // MTU 1200.
  EXPECT_EQ(m.FragmentCount(0), 1u);
  EXPECT_EQ(m.FragmentCount(1), 1u);
  EXPECT_EQ(m.FragmentCount(1200), 1u);
  EXPECT_EQ(m.FragmentCount(1201), 2u);
  EXPECT_EQ(m.FragmentCount(3600), 3u);
}

TEST(V2XModelTest, BigMessagesAreMoreLikelyToBeLost) {
  V2XLinkModel m;
  const double small = m.Evaluate(200.0, 5, 1e6, 200).loss_rate;
  const double big = m.Evaluate(200.0, 5, 1e6, 12000).loss_rate;
  EXPECT_GT(big, small);
}

TEST(V2XModelTest, ThroughputCollapsesWithDensity) {
  V2XLinkModel m;
  double prev_bw = 1e18;
  for (uint32_t n : {1u, 5u, 15u, 40u, 100u}) {
    // Every station offers 300 kbps.
    const auto c = m.Evaluate(50.0, n, 300e3 * n, 1000);
    EXPECT_LT(c.bandwidth_bps, prev_bw);
    prev_bw = c.bandwidth_bps;
  }
  const auto sparse = m.Evaluate(50.0, 2, 600e3, 1000);
  const auto dense = m.Evaluate(50.0, 100, 30e6, 1000);
  EXPECT_LT(dense.bandwidth_bps, 0.05 * sparse.bandwidth_bps);
  EXPECT_GT(dense.loss_rate, sparse.loss_rate);
  EXPECT_GT(dense.latency_ms, sparse.latency_ms);
}

TEST(V2XModelTest, LossIsAProbabilityEverywhere) {
  V2XLinkModel m;
  for (double d : {0.0, 10.0, 300.0, 1e5}) {
    for (uint32_t n : {0u, 1u, 30u, 1000u}) {
      const auto c = m.Evaluate(d, n, 1e8, 5000);
      EXPECT_GE(c.loss_rate, 0.0);
      EXPECT_LE(c.loss_rate, 1.0);
      EXPECT_GE(c.bandwidth_bps, 0.0);
    }
  }
}

TEST(V2XModelTest, ChannelBusyRatioClamps) {
  V2XLinkModel m;
  EXPECT_DOUBLE_EQ(m.ChannelBusyRatio(-5.0), 0.0);
  EXPECT_NEAR(m.ChannelBusyRatio(3e6), 0.5, 1e-12);
  EXPECT_DOUBLE_EQ(m.ChannelBusyRatio(1e9), 1.0);
}

// ─── DCC ────────────────────────────────────────────────────────────────────

TEST(DccTest, RateFactorTableIsMonotonic) {
  EXPECT_DOUBLE_EQ(DccController::RateFactorForCbr(0.0), 1.0);
  EXPECT_DOUBLE_EQ(DccController::RateFactorForCbr(0.35), 0.5);
  EXPECT_DOUBLE_EQ(DccController::RateFactorForCbr(0.45), 0.25);
  EXPECT_DOUBLE_EQ(DccController::RateFactorForCbr(0.55), 0.125);
  EXPECT_DOUBLE_EQ(DccController::RateFactorForCbr(0.9), 0.0625);
  double prev = 2.0;
  for (double c = 0.0; c <= 1.0; c += 0.05) {
    const double f = DccController::RateFactorForCbr(c);
    EXPECT_LE(f, prev);
    prev = f;
  }
}

TEST(DccTest, SmoothingDelaysTheReaction) {
  DccController dcc(0.3);
  EXPECT_DOUBLE_EQ(dcc.Update(0.0), 1.0);
  // A sudden CBR spike to 0.8 does not immediately slam the rate to the minimum.
  const double after_one = dcc.Update(0.8);  // smoothed = 0.24 -> still relaxed.
  EXPECT_DOUBLE_EQ(after_one, 1.0);
  double f = after_one;
  for (int i = 0; i < 20; ++i) f = dcc.Update(0.8);
  EXPECT_DOUBLE_EQ(f, 0.0625);  // Sustained congestion does throttle hard.
  for (int i = 0; i < 30; ++i) f = dcc.Update(0.0);
  EXPECT_DOUBLE_EQ(f, 1.0);     // And it recovers.
}

TEST(DccTest, AdjustBudgetScalesButKeepsAMinimum) {
  DccController dcc(1.0);
  dcc.Update(0.9);  // factor 0.0625
  EXPECT_EQ(dcc.AdjustBudget(4096), 256u);
  EXPECT_EQ(dcc.AdjustBudget(4096, 512), 512u);   // Floor of one unit.
  EXPECT_EQ(dcc.AdjustBudget(100, 512), 100u);    // Never above the budget itself.
}

// ─── Integration with the network simulator ─────────────────────────────────

TEST(V2XIntegrationTest, FarLinkDropsEverythingWhileNearLinkDelivers) {
  ChannelConfig cfg;
  cfg.packet_loss_rate = 0.0;
  cfg.latency_jitter_ms = 0.0;
  NetworkSimulator net(cfg);
  for (auto id : {"A", "B", "C"}) net.RegisterAgent(id);

  V2XLinkModel model;
  auto near = model.Evaluate(30.0, 3, 1e5, 500);
  auto far = model.Evaluate(2000.0, 3, 1e5, 500);
  net.SetLinkConditions("A", "B", near.loss_rate, near.latency_ms, near.bandwidth_bps);
  net.SetLinkConditions("A", "C", far.loss_rate, far.latency_ms, far.bandwidth_bps);

  int to_b = 0, to_c = 0;
  for (int i = 0; i < 50; ++i) {
    ChannelMessage m;
    m.sender_id = "A";
    m.size_bytes = 500;
    m.enqueue_time_s = i * 0.5;  // Spaced out so the bandwidth window never binds.
    m.receiver_id = "B";
    to_b += net.Send(m) ? 1 : 0;
    m.receiver_id = "C";
    to_c += net.Send(m) ? 1 : 0;
  }
  EXPECT_GT(to_b, 45);
  EXPECT_EQ(to_c, 0);
}

TEST(V2XIntegrationTest, SetLinkConditionsIgnoresUnknownAgents) {
  NetworkSimulator net(ChannelConfig{});
  net.RegisterAgent("A");
  net.SetLinkConditions("A", "ghost", 1.0, 1.0, 1.0);  // Must not crash or create state.
  net.SetLinkConditions("A", "A", 1.0, 1.0, 1.0);
  EXPECT_EQ(net.GetTotalStats().total_enqueued, 0u);
}

}  // namespace
}  // namespace omnicopilot
