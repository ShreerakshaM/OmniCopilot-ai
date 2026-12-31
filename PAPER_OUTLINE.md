# Paper / technical report outline

Every claim below names the experiment that supports it and the file the number must come from.
Write a claim only if its result file exists and supports it; otherwise cut the claim or state the
negative result. Numbers are intentionally absent here.

## Working title
Learned communication for cooperative perception under realistic V2X constraints.

## Abstract (write last)
Problem, approach (object-level world model + receiver-aware communication policy), the two or
three results that survived, and the limitations (simulated detector, analytic channel).

## 1. Introduction
- Cooperative perception helps, but the channel is limited and shared.
- Gap (from `prior_art.md`): published methods assume an idealized channel; none trains the
  send/what/to-whom decision under CSMA/CA contention and evaluates transfer to it.
- Contributions: list only the ones the results support (see claims table).

## 2. Related work
V2VNet, OPV2V, DiscoNet, V2X-ViT, CoBEVT, Where2comm (see `docs/md/`). Be explicit that
"communicate only what matters" and "receiver requests missing information" are **not** novel
(Where2comm); position against them on communication-efficiency under realistic channels and on
robustness, **not on mAP**.

## 3. System
3.1 Object-level world model: association (Mahalanobis gating), fusion, Kalman tracking.
3.2 Trust and consensus; anomaly detection.
3.3 Communication: channel, prioritizer, receiver belief model, serializer.
3.4 Realistic V2X model (analytic): path loss, shadowing, CSMA/CA collisions, fragmentation, DCC.
3.5 Active acquisition: request protocol, information value, source selection.
3.6 Reasoning layer (advisory, non-real-time): investigation, feedback as confidence-capped evidence.

## 4. Experimental setup
OPV2V, simulated detector (calibration and why), metrics, seeds, paired comparisons, CIs, tests.
State the detector limitation here, not only in the discussion.

## 5. Results (one subsection per claim)

| Claim | Experiment / script | Result file | Section |
|---|---|---|---|
| Cooperation lifts detection; gain saturates near 4 agents | `analyze_detection_cooperation.py` | `detection_cooperation.json` | 5.1 |
| That lift does not hinge on detector calibration | `sweep_detector_noise.py` | `noise_sweep.json` | 5.1 |
| Prioritization / receiver awareness keep accuracy at less bandwidth | `analyze_communication_bandwidth.py` | `communication_bandwidth.json` | 5.2 |
| A learned policy matches or beats the hand-designed one at equal bandwidth | `train_comms_policy.py` | `rl_policy/rl_summary.json` | 5.3 |
| Learned accuracy-vs-bandwidth curve | `constrained_bandwidth_sweep.py` | `constrained/…` | 5.3 |
| The advantage transfers from an ideal to a realistic channel and grows with density | `transfer_experiment.py` | `transfer/…` | 5.4 |
| Requests find hidden objects faster than passive sharing | `evaluate_active_acquisition.py` | `active.json` | 5.5 |
| Trust and the anomaly detector defend fusion against a spoofer | `adversarial_agent_demo.py` | `adversarial_demo.json` | 5.6 |
| Which components matter | `build_ablation_table.py` | `ablation.md` | 5.7 |
| Investigation (only if a real LLM was used) | `run_investigation_demo.py --llm-url` | `investigation.json` | 5.8 |

Per claim: the measured effect with CI and p, the baseline it is compared with and why that baseline
is fair (equal bandwidth), and the plan's pre-registered target and concern threshold
(`ARCHITECTURE_AND_PLAN.md`, "Concrete Success Criteria"). Report misses against those targets.

## 6. Ablations and negative results
The ablation table; any kill gate that failed; variants that did not help (e.g. if `candidate`
or `+bc` did not beat plain `mlp`; if the bandit variant matches PPO, say the sequential coupling
did not matter).

## 7. Limitations (do not shorten)
Simulated detector; analytic V2X model, no C-V2X Mode 4; ego-only policy, one receiver; scripted
adversary; synthetic investigation scenarios; geometric proxy for blind sectors; reward uses ground
truth as an offline training signal.

## 8. Conclusion and future work
Real detector (OpenCOOD/MMDet3D in a Python 3.10 environment), packet-level MAC, multi-agent RL,
learned attackers.

## Reproducibility statement
`scripts/reproduce.py`, pinned dataset version, seeds, commit hash, result archive location.

## Figures to produce
1. System diagram. 2. Cooperative lift vs. agent count. 3. Accuracy vs. bandwidth (all policies).
4. Learned vs. hand-designed curve (constrained sweep). 5. Transfer across densities.
6. Active vs. passive time-to-detection. 7. Trust traces (`plot_learning_curves.py`).
8. Policy learning curves (`plot_learning_curves.py`).
