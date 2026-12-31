// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// V2X link model — distance- and density-dependent link conditions.
//
// The base Channel takes fixed loss/latency/bandwidth. Real V2X (IEEE 802.11p / ITS-G5
// style broadcast) degrades with distance (path loss + shadowing) and with the number of
// vehicles contending for the medium (CSMA/CA collisions, throughput collapse). This
// module turns (distance, contenders, offered load, message size) into the conditions a
// Channel is configured with, so a policy can be trained and evaluated under realistic
// network mechanics instead of an idealized pipe.
//
// Scope and honesty: this is an ANALYTIC model (log-distance path loss, Gaussian
// shadowing, a Bianchi-style collision estimate), not a packet-level MAC simulator.
// Broadcast frames are not retried, as in 802.11p. C-V2X Mode 4 is not modelled.

#pragma once

#include <cstdint>

namespace omnicopilot {

struct V2XConfig {
  // ── PHY ──
  double tx_power_dbm = 23.0;
  double noise_floor_dbm = -95.0;
  double ref_loss_db = 47.9;          // Free-space loss at 1 m, 5.9 GHz.
  double path_loss_exponent = 2.7;    // Urban/suburban V2V.
  double shadowing_sigma_db = 3.0;
  double fading_sigma_db = 2.0;       // Small-scale fading, folded into the same Gaussian.
  double sinr_threshold_db = 6.0;     // SNR giving 50% frame success.
  double phy_rate_bps = 6e6;          // 802.11p 10 MHz channel, QPSK 1/2.

  // ── MAC (CSMA/CA) ──
  uint32_t cw_min = 15;
  double slot_time_us = 13.0;
  double base_latency_ms = 2.0;       // Fixed stack/processing latency.

  // ── Fragmentation ──
  uint32_t mtu_bytes = 1200;
};

/// Conditions to configure a Channel with (see Channel::SetConditions).
struct LinkConditions {
  double loss_rate = 0.0;       // Message-level loss probability [0, 1].
  double latency_ms = 0.0;
  double bandwidth_bps = 0.0;   // This link's share of the medium.
  double snr_db = 0.0;
  double frame_error_rate = 0.0;  // PHY frame error rate from SNR alone.
  double collision_prob = 0.0;    // MAC collision probability per frame.
  uint32_t fragments = 1;
};

/// Analytic V2X link model.
class V2XLinkModel {
 public:
  explicit V2XLinkModel(V2XConfig config = V2XConfig{});

  /// Mean path loss (dB) at `distance_m` (distances below 1 m are clamped to 1 m).
  double PathLossDb(double distance_m) const;

  /// Mean received SNR (dB) at `distance_m`.
  double SnrDb(double distance_m) const;

  /// Probability a single frame is lost to the radio channel at this distance.
  double FrameErrorRate(double distance_m) const;

  /// CSMA/CA collision probability for a frame, given `num_contenders` stations
  /// (including this one) sharing the medium and the fraction of time each is active
  /// (`duty` in [0, 1]; 1 = saturated).
  double CollisionProbability(uint32_t num_contenders, double duty) const;

  /// Number of frames a message of `message_bytes` is split into (>= 1).
  uint32_t FragmentCount(uint32_t message_bytes) const;

  /// Link conditions for one message.
  /// @param distance_m Sender-receiver distance.
  /// @param num_contenders Stations in carrier-sense range, including the sender.
  /// @param offered_load_bps Total traffic offered to the medium by all contenders.
  /// @param message_bytes Size of the message being sent.
  /// A message is lost if ANY of its fragments is lost.
  LinkConditions Evaluate(double distance_m, uint32_t num_contenders,
                          double offered_load_bps, uint32_t message_bytes) const;

  /// Channel busy ratio [0, 1] for a given total offered load.
  double ChannelBusyRatio(double offered_load_bps) const;

  const V2XConfig& Config() const { return config_; }

 private:
  V2XConfig config_;
};

/// Decentralized congestion control (ETSI-style): shrink the transmit rate as the
/// measured channel busy ratio (CBR) rises, so senders back off before the channel
/// collapses. Uses an exponential moving average of CBR to avoid flapping.
class DccController {
 public:
  /// @param ema_alpha Weight of the newest CBR sample in (0, 1].
  explicit DccController(double ema_alpha = 0.3);

  /// Feed a CBR measurement; returns the allowed fraction of the nominal rate.
  double Update(double cbr);

  /// Allowed fraction of the nominal rate for the current smoothed CBR.
  double RateFactor() const;

  /// Smoothed CBR.
  double SmoothedCbr() const { return cbr_; }

  /// Apply the current rate factor to a byte budget (never returns less than one
  /// `min_unit` unless the budget itself is smaller).
  uint32_t AdjustBudget(uint32_t budget_bytes, uint32_t min_unit = 0) const;

  /// Stateless table: CBR -> rate factor.
  static double RateFactorForCbr(double cbr);

 private:
  double alpha_;
  double cbr_ = 0.0;
  bool primed_ = false;
};

}  // namespace omnicopilot
