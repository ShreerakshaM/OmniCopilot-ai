// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0

#include "cpp/core/communication/v2x_model.h"

#include <algorithm>
#include <cmath>

namespace omnicopilot {

namespace {

double Clamp01(double v) { return std::clamp(v, 0.0, 1.0); }

// Standard normal CDF.
double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

}  // namespace

V2XLinkModel::V2XLinkModel(V2XConfig config) : config_(config) {}

double V2XLinkModel::PathLossDb(double distance_m) const {
  const double d = std::max(distance_m, 1.0);
  return config_.ref_loss_db + 10.0 * config_.path_loss_exponent * std::log10(d);
}

double V2XLinkModel::SnrDb(double distance_m) const {
  return config_.tx_power_dbm - PathLossDb(distance_m) - config_.noise_floor_dbm;
}

double V2XLinkModel::FrameErrorRate(double distance_m) const {
  // Shadowing and fading are Gaussian in dB, so frame success at a given mean SNR is
  // Phi((snr - threshold) / sigma_total).
  const double sigma = std::hypot(config_.shadowing_sigma_db, config_.fading_sigma_db);
  const double margin = SnrDb(distance_m) - config_.sinr_threshold_db;
  if (sigma <= 0.0) return margin >= 0.0 ? 0.0 : 1.0;
  return Clamp01(1.0 - Phi(margin / sigma));
}

double V2XLinkModel::CollisionProbability(uint32_t num_contenders, double duty) const {
  if (num_contenders <= 1) return 0.0;
  const double tau = 2.0 / (static_cast<double>(config_.cw_min) + 1.0);
  // Contenders that actually have a frame queued: the others stay silent.
  const double active_others = (static_cast<double>(num_contenders) - 1.0) * Clamp01(duty);
  return Clamp01(1.0 - std::pow(1.0 - tau, active_others));
}

uint32_t V2XLinkModel::FragmentCount(uint32_t message_bytes) const {
  const uint32_t mtu = std::max<uint32_t>(config_.mtu_bytes, 1);
  if (message_bytes == 0) return 1;
  return (message_bytes + mtu - 1) / mtu;
}

double V2XLinkModel::ChannelBusyRatio(double offered_load_bps) const {
  if (config_.phy_rate_bps <= 0.0) return 1.0;
  return Clamp01(std::max(offered_load_bps, 0.0) / config_.phy_rate_bps);
}

LinkConditions V2XLinkModel::Evaluate(double distance_m, uint32_t num_contenders,
                                      double offered_load_bps,
                                      uint32_t message_bytes) const {
  LinkConditions out;
  const uint32_t contenders = std::max<uint32_t>(num_contenders, 1);
  const double duty = ChannelBusyRatio(offered_load_bps);

  out.snr_db = SnrDb(distance_m);
  out.frame_error_rate = FrameErrorRate(distance_m);
  out.collision_prob = CollisionProbability(contenders, duty);
  out.fragments = FragmentCount(message_bytes);

  // A frame survives the channel AND the MAC; a message needs every fragment.
  const double frame_loss =
      1.0 - (1.0 - out.frame_error_rate) * (1.0 - out.collision_prob);
  out.loss_rate = Clamp01(1.0 - std::pow(1.0 - frame_loss, static_cast<double>(out.fragments)));

  // Throughput share: the medium is split among contenders and degraded by collisions.
  const double active = 1.0 + (static_cast<double>(contenders) - 1.0) * duty;
  out.bandwidth_bps = config_.phy_rate_bps * (1.0 - out.collision_prob) / std::max(active, 1.0);

  // Latency: stack + mean backoff (grows with collisions) + time to send the message.
  const double backoff_ms = (static_cast<double>(config_.cw_min) / 2.0) *
                            config_.slot_time_us * 1e-3 * (1.0 + 2.0 * out.collision_prob);
  const double tx_ms = out.bandwidth_bps > 0.0
                           ? static_cast<double>(message_bytes) * 8.0 / out.bandwidth_bps * 1e3
                           : 0.0;
  out.latency_ms = config_.base_latency_ms + backoff_ms + tx_ms;
  return out;
}

// ─── DCC ────────────────────────────────────────────────────────────────────

DccController::DccController(double ema_alpha)
    : alpha_(std::clamp(ema_alpha, 1e-3, 1.0)) {}

double DccController::RateFactorForCbr(double cbr) {
  // ETSI TS 102 687-style states: relaxed / active 1-3 / restrictive.
  if (cbr < 0.30) return 1.0;
  if (cbr < 0.40) return 0.5;
  if (cbr < 0.50) return 0.25;
  if (cbr < 0.60) return 0.125;
  return 0.0625;
}

double DccController::Update(double cbr) {
  const double sample = Clamp01(cbr);
  if (!primed_) {
    cbr_ = sample;
    primed_ = true;
  } else {
    cbr_ = alpha_ * sample + (1.0 - alpha_) * cbr_;
  }
  return RateFactor();
}

double DccController::RateFactor() const { return RateFactorForCbr(cbr_); }

uint32_t DccController::AdjustBudget(uint32_t budget_bytes, uint32_t min_unit) const {
  const auto scaled = static_cast<uint32_t>(static_cast<double>(budget_bytes) * RateFactor());
  return std::max(scaled, std::min(min_unit, budget_bytes));
}

}  // namespace omnicopilot
