// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// Python bindings for anomaly detection and active information acquisition.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cpp/core/active_acquisition/info_value.h"
#include "cpp/core/active_acquisition/request_manager.h"
#include "cpp/core/active_acquisition/source_selector.h"
#include "cpp/core/trust/anomaly.h"

namespace py = pybind11;

namespace omnicopilot {

void BindSafety(py::module_& m) {
  // ── Anomaly detection ──
  py::enum_<AnomalyType>(m, "AnomalyType")
      .value("PHYSICS_VIOLATION", AnomalyType::kPhysicsViolation)
      .value("CONSENSUS_DEVIATION", AnomalyType::kConsensusDeviation)
      .value("TEMPORAL_INCONSISTENCY", AnomalyType::kTemporalInconsistency)
      .value("STATISTICAL_OUTLIER", AnomalyType::kStatisticalOutlier);

  py::class_<AnomalyReport>(m, "AnomalyReport")
      .def(py::init<>())
      .def_readonly("agent_id", &AnomalyReport::agent_id)
      .def_readonly("type", &AnomalyReport::type)
      .def_readonly("severity", &AnomalyReport::severity)
      .def_readonly("description", &AnomalyReport::description)
      .def_readonly("timestamp_s", &AnomalyReport::timestamp_s);

  py::class_<AnomalyConfig>(m, "AnomalyConfig")
      .def(py::init<>())
      .def_readwrite("max_vehicle_speed_mps", &AnomalyConfig::max_vehicle_speed_mps)
      .def_readwrite("max_pedestrian_speed_mps", &AnomalyConfig::max_pedestrian_speed_mps)
      .def_readwrite("max_cyclist_speed_mps", &AnomalyConfig::max_cyclist_speed_mps)
      .def_readwrite("max_dimension_m", &AnomalyConfig::max_dimension_m)
      .def_readwrite("temporal_slack_m", &AnomalyConfig::temporal_slack_m)
      .def_readwrite("consensus_deviation_m", &AnomalyConfig::consensus_deviation_m)
      .def_readwrite("min_consensus_peers", &AnomalyConfig::min_consensus_peers);

  py::class_<AnomalyDetector>(m, "AnomalyDetector")
      .def(py::init<>())
      .def(py::init<AnomalyConfig>())
      .def("check", &AnomalyDetector::Check, py::arg("obs"), py::arg("world_state"))
      .def("check_consensus", &AnomalyDetector::CheckConsensus, py::arg("obs"),
           py::arg("others"));

  // ── Active acquisition ──
  py::class_<InfoValueConfig>(m, "InfoValueConfig")
      .def(py::init<>())
      .def_readwrite("sensor_range_m", &InfoValueConfig::sensor_range_m)
      .def_readwrite("uncertainty_scale_m", &InfoValueConfig::uncertainty_scale_m)
      .def_readwrite("max_uncertainty_reduction_fraction",
                     &InfoValueConfig::max_uncertainty_reduction_fraction)
      .def_readwrite("safety_critical_boost", &InfoValueConfig::safety_critical_boost)
      .def_readwrite("cost_base", &InfoValueConfig::cost_base)
      .def_readwrite("cost_per_meter", &InfoValueConfig::cost_per_meter);

  py::class_<InfoValueEstimate>(m, "InfoValueEstimate")
      .def(py::init<>())
      .def_readonly("agent_id", &InfoValueEstimate::agent_id)
      .def_readonly("expected_information_gain", &InfoValueEstimate::expected_information_gain)
      .def_readonly("expected_uncertainty_reduction",
                    &InfoValueEstimate::expected_uncertainty_reduction)
      .def_readonly("cost", &InfoValueEstimate::cost)
      .def_readonly("net_value", &InfoValueEstimate::net_value);

  py::class_<InfoValueEstimator>(m, "InfoValueEstimator")
      .def(py::init<>())
      .def(py::init<InfoValueConfig>())
      .def("estimate", &InfoValueEstimator::Estimate, py::arg("target"),
           py::arg("available_agents"), py::arg("agent_positions"),
           py::arg("agent_trusts"));

  py::class_<SourceSelectionConfig>(m, "SourceSelectionConfig")
      .def(py::init<>())
      .def_readwrite("max_requests_per_agent", &SourceSelectionConfig::max_requests_per_agent)
      .def_readwrite("max_total_requests", &SourceSelectionConfig::max_total_requests)
      .def_readwrite("min_net_value", &SourceSelectionConfig::min_net_value)
      .def_readwrite("max_sources_per_query", &SourceSelectionConfig::max_sources_per_query);

  py::class_<SourceSelector>(m, "SourceSelector")
      .def(py::init<SourceSelectionConfig>())
      .def("select",
           py::overload_cast<const std::vector<InfoValueEstimate>&>(
               &SourceSelector::Select, py::const_),
           py::arg("estimates"))
      .def("select",
           py::overload_cast<const std::vector<InfoValueEstimate>&,
                             const std::unordered_map<std::string, uint32_t>&>(
               &SourceSelector::Select, py::const_),
           py::arg("estimates"), py::arg("outstanding_by_agent"));

  py::class_<RequestManagerConfig>(m, "RequestManagerConfig")
      .def(py::init<>())
      .def_readwrite("request_timeout_s", &RequestManagerConfig::request_timeout_s)
      .def_readwrite("max_requests_per_tick", &RequestManagerConfig::max_requests_per_tick)
      .def_readwrite("request_size_bytes", &RequestManagerConfig::request_size_bytes);

  py::class_<InfoRequest>(m, "InfoRequest")
      .def(py::init<>())
      .def_readonly("request_id", &InfoRequest::request_id)
      .def_readonly("target_agent_id", &InfoRequest::target_agent_id)
      .def_readonly("target_entity_id", &InfoRequest::target_entity_id)
      .def_readonly("target_location", &InfoRequest::target_location)
      .def_readonly("sent_time_s", &InfoRequest::sent_time_s)
      .def_readonly("deadline_s", &InfoRequest::deadline_s)
      .def_readonly("expected_gain", &InfoRequest::expected_gain);

  py::class_<RequestManager::Stats>(m, "RequestStats")
      .def(py::init<>())
      .def_readonly("total_sent", &RequestManager::Stats::total_sent)
      .def_readonly("total_fulfilled", &RequestManager::Stats::total_fulfilled)
      .def_readonly("total_timed_out", &RequestManager::Stats::total_timed_out)
      .def_readonly("mean_response_time_s", &RequestManager::Stats::mean_response_time_s)
      .def_readonly("mean_information_gain", &RequestManager::Stats::mean_information_gain)
      .def_readonly("total_request_bytes", &RequestManager::Stats::total_request_bytes);

  py::class_<RequestManager>(m, "RequestManager")
      .def(py::init<RequestManagerConfig>())
      .def("submit_request", &RequestManager::SubmitRequest,
           py::arg("target_agent_id"), py::arg("target_entity_id"),
           py::arg("location"), py::arg("current_time_s"), py::arg("expected_gain"))
      .def("record_response",
           py::overload_cast<const std::string&, const std::vector<Observation>&,
                             double>(&RequestManager::RecordResponse),
           py::arg("request_id"), py::arg("observations"), py::arg("current_time_s"))
      .def("tick", &RequestManager::Tick)
      .def("get_pending_requests", &RequestManager::GetPendingRequests)
      .def("get_stats", &RequestManager::GetStats);
}

}  // namespace omnicopilot
