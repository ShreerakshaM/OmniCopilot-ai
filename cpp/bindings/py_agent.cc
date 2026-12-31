// Copyright 2024 OmniCopilot Authors
// SPDX-License-Identifier: Apache-2.0
//
// Python bindings for the Agent runtime.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cpp/core/agent/agent.h"

namespace py = pybind11;

namespace omnicopilot {

void BindAgent(py::module_& m) {
  py::class_<AgentConfig>(m, "AgentConfig")
      .def(py::init<>())
      .def_readwrite("agent_id", &AgentConfig::agent_id)
      .def_readwrite("initial_position", &AgentConfig::initial_position)
      .def_readwrite("prioritization", &AgentConfig::prioritization)
      .def_readwrite("receiver_model", &AgentConfig::receiver_model)
      .def_readwrite("tx_budget_bytes_per_step", &AgentConfig::tx_budget_bytes_per_step)
      .def_readwrite("bytes_per_observation", &AgentConfig::bytes_per_observation)
      .def_readwrite("incoming_trust", &AgentConfig::incoming_trust)
      .def_readwrite("share_observations", &AgentConfig::share_observations);

  py::class_<Agent::Stats>(m, "AgentStats")
      .def(py::init<>())
      .def_readonly("messages_received", &Agent::Stats::messages_received)
      .def_readonly("messages_ignored_misaddressed", &Agent::Stats::messages_ignored_misaddressed)
      .def_readonly("messages_ignored_malformed", &Agent::Stats::messages_ignored_malformed)
      .def_readonly("observations_received", &Agent::Stats::observations_received)
      .def_readonly("observations_sent", &Agent::Stats::observations_sent)
      .def_readonly("observations_suppressed", &Agent::Stats::observations_suppressed)
      .def_readonly("bytes_sent", &Agent::Stats::bytes_sent);

  py::class_<Agent>(m, "Agent")
      .def(py::init<AgentConfig>())
      .def("add_peer", &Agent::AddPeer, py::arg("peer_id"), py::arg("position"))
      .def("get_stats", &Agent::GetStats)
      .def("step", &Agent::Step)
      .def("get_outgoing_messages", &Agent::GetOutgoingMessages)
      .def("get_world_model", &Agent::GetWorldModel, py::return_value_policy::reference)
      .def("get_position", &Agent::GetPosition)
      .def("set_position", &Agent::SetPosition)
      .def("get_id", &Agent::GetId);
}

}  // namespace omnicopilot
