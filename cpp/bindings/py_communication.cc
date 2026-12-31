// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// Python bindings for the Communication layer.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cpp/core/communication/channel.h"
#include "cpp/core/communication/prioritizer.h"
#include "cpp/core/communication/receiver_model.h"
#include "cpp/core/communication/v2x_model.h"

namespace py = pybind11;

namespace omnicopilot {

void BindCommunication(py::module_& m) {
  // ChannelConfig
  py::class_<ChannelConfig>(m, "ChannelConfig")
      .def(py::init<>())
      .def_readwrite("max_bandwidth_bps", &ChannelConfig::max_bandwidth_bps)
      .def_readwrite("base_latency_ms", &ChannelConfig::base_latency_ms)
      .def_readwrite("latency_jitter_ms", &ChannelConfig::latency_jitter_ms)
      .def_readwrite("packet_loss_rate", &ChannelConfig::packet_loss_rate)
      .def_readwrite("max_queue_depth", &ChannelConfig::max_queue_depth);

  // ChannelState
  py::class_<ChannelState>(m, "ChannelState")
      .def(py::init<>())
      .def_readwrite("available_bandwidth_bps", &ChannelState::available_bandwidth_bps)
      .def_readwrite("current_latency_ms", &ChannelState::current_latency_ms)
      .def_readwrite("current_loss_rate", &ChannelState::current_loss_rate)
      .def_readwrite("utilization", &ChannelState::utilization)
      .def_readwrite("queue_depth", &ChannelState::queue_depth);

  // ChannelMessage
  py::class_<ChannelMessage>(m, "ChannelMessage")
      .def(py::init<>())
      .def_readwrite("message_id", &ChannelMessage::message_id)
      .def_readwrite("sender_id", &ChannelMessage::sender_id)
      .def_readwrite("receiver_id", &ChannelMessage::receiver_id)
      .def_readwrite("size_bytes", &ChannelMessage::size_bytes)
      .def_readwrite("enqueue_time_s", &ChannelMessage::enqueue_time_s)
      .def_readwrite("delivery_time_s", &ChannelMessage::delivery_time_s)
      .def_readwrite("payload", &ChannelMessage::payload);

  // Channel
  py::class_<Channel>(m, "Channel")
      .def(py::init<ChannelConfig>())
      .def("enqueue", &Channel::Enqueue)
      .def("tick", &Channel::Tick)
      .def("get_state", &Channel::GetState)
      .def("get_stats", &Channel::GetStats)
      .def("set_conditions", &Channel::SetConditions)
      .def("reset", &Channel::Reset);

  // Channel::Stats
  py::class_<Channel::Stats>(m, "ChannelStats")
      .def(py::init<>())
      .def_readonly("total_enqueued", &Channel::Stats::total_enqueued)
      .def_readonly("total_delivered", &Channel::Stats::total_delivered)
      .def_readonly("total_dropped_loss", &Channel::Stats::total_dropped_loss)
      .def_readonly("total_dropped_queue", &Channel::Stats::total_dropped_queue)
      .def_readonly("total_bytes_transmitted", &Channel::Stats::total_bytes_transmitted)
      .def_readonly("mean_latency_ms", &Channel::Stats::mean_latency_ms);

  // PrioritizationWeights
  py::class_<PrioritizationWeights>(m, "PrioritizationWeights")
      .def(py::init<>())
      .def_readwrite("safety_relevance", &PrioritizationWeights::safety_relevance)
      .def_readwrite("confidence", &PrioritizationWeights::confidence)
      .def_readwrite("novelty", &PrioritizationWeights::novelty)
      .def_readwrite("time_sensitivity", &PrioritizationWeights::time_sensitivity)
      .def_readwrite("receiver_benefit", &PrioritizationWeights::receiver_benefit);

  // ScoredObservation
  py::class_<ScoredObservation>(m, "ScoredObservation")
      .def(py::init<>())
      .def_readwrite("observation", &ScoredObservation::observation)
      .def_readwrite("total_score", &ScoredObservation::total_score)
      .def_readwrite("safety_score", &ScoredObservation::safety_score)
      .def_readwrite("confidence_score", &ScoredObservation::confidence_score)
      .def_readwrite("novelty_score", &ScoredObservation::novelty_score)
      .def_readwrite("time_sensitivity_score", &ScoredObservation::time_sensitivity_score)
      .def_readwrite("receiver_benefit_score", &ScoredObservation::receiver_benefit_score)
      .def_readwrite("target_receiver", &ScoredObservation::target_receiver);

  // PrioritizationResult
  py::class_<PrioritizationResult>(m, "PrioritizationResult")
      .def(py::init<>())
      .def_readwrite("selected", &PrioritizationResult::selected)
      .def_readwrite("suppressed", &PrioritizationResult::suppressed)
      .def_readwrite("total_selected_value", &PrioritizationResult::total_selected_value)
      .def_readwrite("total_suppressed_value", &PrioritizationResult::total_suppressed_value);

  // Prioritizer
  py::class_<Prioritizer>(m, "Prioritizer")
      .def(py::init<PrioritizationWeights>())
      .def("prioritize", &Prioritizer::Prioritize,
           py::arg("observations"), py::arg("budget_bytes"),
           py::arg("bytes_per_observation") = 256)
      .def("score", &Prioritizer::Score)
      .def("score_for_receiver", &Prioritizer::ScoreForReceiver,
           py::arg("obs"), py::arg("receiver_model"), py::arg("receiver_id"),
           py::arg("current_time_s"))
      .def("prioritize_for_receiver", &Prioritizer::PrioritizeForReceiver,
           py::arg("observations"), py::arg("receiver_model"),
           py::arg("receiver_id"), py::arg("current_time_s"),
           py::arg("budget_bytes"), py::arg("bytes_per_observation") = 256);

  // ReceiverModelConfig
  py::class_<ReceiverModelConfig>(m, "ReceiverModelConfig")
      .def(py::init<>())
      .def_readwrite("belief_decay_halflife_s", &ReceiverModelConfig::belief_decay_halflife_s)
      .def_readwrite("novelty_threshold", &ReceiverModelConfig::novelty_threshold)
      .def_readwrite("spatial_match_radius_m", &ReceiverModelConfig::spatial_match_radius_m)
      .def_readwrite("position_change_scale_m", &ReceiverModelConfig::position_change_scale_m)
      .def_readwrite("prune_threshold", &ReceiverModelConfig::prune_threshold);

  // ReceiverModel (non-copyable; holds beliefs about each receiver)
  py::class_<ReceiverModel>(m, "ReceiverModel")
      .def(py::init<ReceiverModelConfig>())
      .def("register_agent", &ReceiverModel::RegisterAgent,
           py::arg("agent_id"), py::arg("initial_position"))
      .def("update_agent_position", &ReceiverModel::UpdateAgentPosition)
      .def("record_transmission",
           py::overload_cast<const std::string&, const std::string&,
                             const Position3D&, double, double>(
               &ReceiverModel::RecordTransmission),
           py::arg("receiver_id"), py::arg("entity_id"), py::arg("position"),
           py::arg("confidence"), py::arg("time_s"))
      .def("estimate_novelty", &ReceiverModel::EstimateNovelty)
      .def("estimate_information_gain", &ReceiverModel::EstimateInformationGain)
      .def("tick", &ReceiverModel::Tick);

  // ── Realistic V2X link model (Phase 8.5) ──
  py::class_<V2XConfig>(m, "V2XConfig")
      .def(py::init<>())
      .def_readwrite("tx_power_dbm", &V2XConfig::tx_power_dbm)
      .def_readwrite("noise_floor_dbm", &V2XConfig::noise_floor_dbm)
      .def_readwrite("ref_loss_db", &V2XConfig::ref_loss_db)
      .def_readwrite("path_loss_exponent", &V2XConfig::path_loss_exponent)
      .def_readwrite("shadowing_sigma_db", &V2XConfig::shadowing_sigma_db)
      .def_readwrite("fading_sigma_db", &V2XConfig::fading_sigma_db)
      .def_readwrite("sinr_threshold_db", &V2XConfig::sinr_threshold_db)
      .def_readwrite("phy_rate_bps", &V2XConfig::phy_rate_bps)
      .def_readwrite("cw_min", &V2XConfig::cw_min)
      .def_readwrite("slot_time_us", &V2XConfig::slot_time_us)
      .def_readwrite("base_latency_ms", &V2XConfig::base_latency_ms)
      .def_readwrite("mtu_bytes", &V2XConfig::mtu_bytes);

  py::class_<LinkConditions>(m, "LinkConditions")
      .def(py::init<>())
      .def_readonly("loss_rate", &LinkConditions::loss_rate)
      .def_readonly("latency_ms", &LinkConditions::latency_ms)
      .def_readonly("bandwidth_bps", &LinkConditions::bandwidth_bps)
      .def_readonly("snr_db", &LinkConditions::snr_db)
      .def_readonly("frame_error_rate", &LinkConditions::frame_error_rate)
      .def_readonly("collision_prob", &LinkConditions::collision_prob)
      .def_readonly("fragments", &LinkConditions::fragments);

  py::class_<V2XLinkModel>(m, "V2XLinkModel")
      .def(py::init<V2XConfig>(), py::arg("config") = V2XConfig{})
      .def("path_loss_db", &V2XLinkModel::PathLossDb)
      .def("snr_db", &V2XLinkModel::SnrDb)
      .def("frame_error_rate", &V2XLinkModel::FrameErrorRate)
      .def("collision_probability", &V2XLinkModel::CollisionProbability,
           py::arg("num_contenders"), py::arg("duty"))
      .def("fragment_count", &V2XLinkModel::FragmentCount)
      .def("channel_busy_ratio", &V2XLinkModel::ChannelBusyRatio)
      .def("evaluate", &V2XLinkModel::Evaluate, py::arg("distance_m"),
           py::arg("num_contenders"), py::arg("offered_load_bps"),
           py::arg("message_bytes"));

  py::class_<DccController>(m, "DccController")
      .def(py::init<double>(), py::arg("ema_alpha") = 0.3)
      .def("update", &DccController::Update)
      .def("rate_factor", &DccController::RateFactor)
      .def("smoothed_cbr", &DccController::SmoothedCbr)
      .def("adjust_budget", &DccController::AdjustBudget, py::arg("budget_bytes"),
           py::arg("min_unit") = 0)
      .def_static("rate_factor_for_cbr", &DccController::RateFactorForCbr);
}

}  // namespace omnicopilot
