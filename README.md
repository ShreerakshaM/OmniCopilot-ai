# OmniCopilot

**Cooperative perception under communication constraints.**

Several vehicles with partial views build a shared, uncertainty-aware picture of the road.
The question this project studies: *when the network is limited and realistic, can a
communication policy that decides what to send, to whom and when beat sending everything or
hand-written rules, and does that advantage survive when training assumed an ideal channel?*

> **Scope note — read first.** Perception is **simulated**: ground-truth objects degraded by a
> literature-calibrated noise, dropout and false-positive model. No neural detector is
> integrated. Results are therefore **relative comparisons** (cooperative lift, bandwidth
> saved, learned vs. hand-designed at equal bandwidth), not absolute detection accuracy, and
> must not be compared with published mAP. The V2X channel is an **analytic** model, not a
> packet-level MAC simulator. See [Declared limitations](ARCHITECTURE_AND_PLAN.md).

---

## Status

| Area | State |
|---|---|
| World model, fusion, tracking (C++), trust, Byzantine consensus | Implemented; Results 03 and 05 measured |
| Communication: channel, prioritizer, receiver model, serializer, network sim, V2X link model, DCC | Implemented and unit-tested |
| RL communication policy (PPO variants, imitation warm start, constrained bandwidth) | Implemented; **experiments not yet run** |
| Transfer experiment (ideal training → realistic V2X) | Implemented; **not yet run** |
| Active information acquisition (C++ + evaluation harness) | Implemented; **evaluation not yet run** |
| Anomaly detector, ablation table, detector-noise sweep | Implemented; **not yet run** |
| LLM investigation layer (agent, RAG, feedback loop) | Implemented and tested offline; **needs a real LLM to be evaluated** |

`scripts/summarize_results.py` writes `results/SUMMARY.md` from the experiment output files;
anything not run is printed as **NOT RUN**. This README does not hard-code numbers that were
not produced by the code in this repository.

### Measured so far (simulated detector, OPV2V `opv2v-2`)

| Result | Finding |
|---|---|
| Cooperation lift ([`results/03`](results/03_detection_cooperation.md)) | Cooperative fusion lifts mAP by **+0.157** (0.251 → 0.409) and recall 0.45 → 0.70 at flat precision; gain rises with agent count and saturates around 4–5 agents; stable over 3 seeds |
| Trust under a spoofer ([`results/05`](results/05_adversarial_robustness.md)) | Adversary trust falls to **0.05** while honest agents keep **0.88**; trust protects mAP by **+0.044** |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  PYTHON: RL (Gymnasium + SB3 PPO), evaluation, reasoning     │
│  (LLM client, RAG, investigation, feedback), experiments     │
└──────────────────────────┬──────────────────────────────────┘
                           │ pybind11 (_omnicopilot_cpp)
┌──────────────────────────┴──────────────────────────────────┐
│  C++17 CORE: world model, fusion + Kalman tracking, trust,   │
│  anomaly detection, communication (channel, prioritizer,     │
│  receiver model, serializer, V2X link model, DCC), active    │
│  acquisition, agent runtime, network simulator               │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────┴──────────────────────────────────┐
│  DATA: OPV2V loader, simulated detector                      │
└─────────────────────────────────────────────────────────────┘
```

The reasoning layer (LLM) is **advisory and non-real-time**. It never runs in the perception /
fusion / communication loop, and its output is confidence-weighted evidence, never a command.

## Quick start

Tested on Linux with Python ≥ 3.11 (the project requires it) and a C++17 toolchain.

```bash
# C++ core. Needs CMake >= 3.22, Ninja and a C++17 compiler. Eigen, spdlog, GoogleTest and
# pybind11 are downloaded automatically when not installed (network access to GitHub/GitLab).
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DOMNICOPILOT_BUILD_TESTS=ON -DOMNICOPILOT_BUILD_BINDINGS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# Python (minimum for the experiments)
pip install numpy scipy pyyaml gymnasium stable-baselines3 torch
pytest tests/unit
```

Download OPV2V (see [`docs/datasets.md`](docs/datasets.md)), then:

```bash
python scripts/reproduce.py --list                      # every headline result and what it needs
python scripts/reproduce.py --result all --data-root <OPV2V>/test --module-dir build/cpp \
       --out-dir results/repro --dry-run                # print the exact commands
python scripts/reproduce.py --result all --preset fast ...   # smoke run (do NOT report these numbers)
python scripts/reproduce.py --result summary --out-dir results/repro
```

A guided walkthrough that needs no dataset: `python scripts/demo.py` (add
`--module-dir build/cpp` for the V2X-channel and closed-loop sections).

### Running on Kaggle
Kaggle's runtime is Python 3.12; the simulated detector avoids the spconv/mmcv problem that
blocked a neural detector there. Build the C++ module in the notebook (`apt-get install ninja-build`; internet must be on so CMake can
fetch the dependencies), then use `scripts/reproduce.py`. Save
`results/` as a Kaggle output; session files are lost.

## Experiments

| Question | Script | Output |
|---|---|---|
| Does cooperation help? | `analyze_detection_cooperation.py` | `detection_cooperation.json` |
| Does that survive worse/better detectors? | `sweep_detector_noise.py` | `noise_sweep.json` |
| Does smart communication save bandwidth? | `analyze_communication_bandwidth.py` | `communication_bandwidth.json` |
| Does learning beat engineering, at equal bandwidth? | `train_comms_policy.py` (variants `mlp`, `candidate`, `+bc`, `+bandit`) | `rl_policy/rl_summary.json` |
| Learned accuracy-vs-bandwidth curve | `constrained_bandwidth_sweep.py` | `constrained/…` |
| Does the advantage transfer to realistic V2X and grow with density? | `transfer_experiment.py` | `transfer/…` |
| Do requests find hidden objects faster? | `evaluate_active_acquisition.py` | `active.json` |
| Does trust / anomaly detection defend fusion? | `adversarial_agent_demo.py` | `adversarial_demo.json` |
| Which components matter? | `build_ablation_table.py` | `ablation.md` |
| LLM investigation (single vs. team) | `run_investigation_demo.py --llm-url …` | `investigation.json` |

All comparisons use the same scenes and detector noise for every policy within a seed,
report mean ± std over seeds, and give a paired bootstrap CI and t-test.

## Project structure

```
proto/                 Protobuf definitions
cpp/core/              World model, communication, trust, active acquisition, agent
cpp/sim/               Network simulator (scenario engine / OPV2V replay are unimplemented stubs)
cpp/bindings/          pybind11 module
cpp/tests/             GoogleTest suites
python/omnicopilot/
  data/                OPV2V loader
  perception/          Simulated detector (OpenCOOD wrapper is an unimplemented extension point)
  rl/                  Environment, delivery models, policy, imitation, constrained RL, PPO factory
  reasoning/           LLM client, RAG store, investigation agent/team, feedback loop
  evaluation/          Metrics, paired statistics, harnesses, result summaries
scripts/               Experiment entry points (see table above) and reproduce.py
tests/unit/            Python tests
results/               Written results and caveats
```

## Quality

Python: `ruff`, `mypy`; C++: `clang-format`, `clang-tidy`; tests with pytest and GoogleTest.
Several test suites run against fake backends (fake dataset, fake world model, scripted LLM)
so logic is tested without data or a GPU; those tests do not validate fusion quality.

## Honest limitations

1. Simulated detector (see the scope note). A detector-noise sweep checks that conclusions do
   not hinge on one calibration, but it is not a real-detector test.
2. Analytic V2X model; no C-V2X Mode 4; ego-only policy with one fixed receiver.
3. Scripted adversary, not a learned attacker.
4. LLM results are meaningful only with a real model; the offline default is a heuristic
   stand-in. The synthetic investigation scenarios encode their own signal-to-cause mapping.
5. Active-acquisition "blind sectors" are a geometric proxy (no road map).

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Citation

```bibtex
@software{omnicopilot,
  title  = {OmniCopilot: Cooperative Perception Under Communication Constraints},
  author = {TODO: authors},
  year   = {TODO},
  url    = {TODO: repository URL}
}
```
