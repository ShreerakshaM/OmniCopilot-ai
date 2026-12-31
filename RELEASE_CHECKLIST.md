# Release checklist

Each item says how to check it. "Observed" notes record what was true when this list was
written, so you can tell what is already done. Do the blocking items first.

## Blocking (do not publish until done)

- [ ] **A real build passes.** `cmake -B build -G Ninja -DOMNICOPILOT_BUILD_TESTS=ON
      -DOMNICOPILOT_BUILD_BINDINGS=ON && cmake --build build && ctest --test-dir build`.
      *Observed:* the `Agent` tests, the pybind11 bindings (`py_safety.cc` and the extended
      `py_communication.cc` / `py_agent.cc`) and the new CMake entries were never compiled together.
- [ ] **Python tests pass on 3.11 and 3.12** with the declared dependencies:
      `uv sync --extra dev && uv run pytest tests/unit`.
      *Observed:* `stable-baselines3` and `pyyaml` were missing from `pyproject.toml`; both are now
      declared. SB3 construction (`rl/ppo_factory.py`, `rl/policy.py` `_build`) has not run against a
      real SB3 version.
- [ ] **Every headline number comes from `scripts/reproduce.py`** run on the pinned data, with the
      commit hash and OPV2V version recorded next to the results. No number in the README, paper or
      slides that is not in `results/SUMMARY.md`.
- [ ] **Kill gates decided on evidence** and written down: Gate B (communication), Gate C (RL).
      A failed gate is a valid result; report it.
- [ ] **Limitations are stated where results are** (README, paper abstract/discussion, slides):
      simulated detector, analytic V2X model, scripted adversary, synthetic investigation scenarios.
- [ ] **No retracted numbers in circulation.** `grep -rn "2\.45\|2\.38\|4\.27" --include=*.md .` may
      only hit the retraction notices (Results 01 and 02, and the "Retracted/corrected" note in
      `ARCHITECTURE_AND_PLAN.md`). *Observed:* `task_2.1_detector_integration_spec.md:115` still cites
      the retracted 2.45x ceiling; fix it or delete that spec (2a is dropped).

## Licensing and data

- [ ] Code is Apache-2.0 (`LICENSE`). **OPV2V is CC BY-NC 4.0**: the dataset is not redistributed, is
      not covered by the code license, and non-commercial terms apply to results derived from it.
      Say so in the README and do not commit data or derived data.
- [ ] Papers in `docs/paper/*.pdf` are third-party copyrighted. Check redistribution rights, or
      replace them with links and keep only your own summaries (`docs/md/`).
- [ ] Fill in the BibTeX in the README (`author`, `year`, `url` are TODO) and `pyproject.toml` metadata.
- [ ] License headers: files say `Copyright 2024 OmniCopilot Authors`. Decide the real holder/year.

## Repository hygiene

- [ ] Remove build artifacts from the tree: `find . -name __pycache__ -o -name '*.pyc'`.
      *Observed:* 9 `__pycache__` directories and 75 `.pyc` files are present. `.gitignore` already
      covers them; they predate it.
- [ ] Remove duplicated files. *Observed (verified byte-identical with `cmp`):* `CODE_DEEP_DIVE.md`
      vs `docs/CODE_DEEP_DIVE.md`, `setup.md` vs `docs/setup.md`, `datasets.md` vs `docs/datasets.md`,
      and all three files in `docker/` vs `docs/docker/`; `03_cooperation_analysis.ipynb` at the root **differs** from
      `notebooks/03_cooperation_analysis.ipynb` (keep the newer, drop the other). Fix links afterwards.
- [ ] Move the root-level planning documents (`task_*_spec.md`, `OmniCopilot_Refined.md`,
      `tools_and_setup.md`, `prior_art.md`) under `docs/` or `docs/planning/`; fix references
      (`ARCHITECTURE_AND_PLAN.md` mentions `docs/prior_art.md` and `docs/results/`).
- [ ] Delete or implement the remaining stubs, and say so in the README either way:
      `cpp/sim/scenario_engine.cc`, `cpp/sim/opv2v_replay.cc`, `python/omnicopilot/rl/train.py`
      (superseded by the SB3 scripts), `perception/cooperative.py`, `fusion/calibration.py`,
      `fusion/uncertainty.py`, `fusion/algorithms.py` (Bayesian update).
- [ ] The stale `docs/CODE_DEEP_DIVE.md` still documents the old stubs and the old (broken)
      `AblationResult`; regenerate or delete it.

## CI

- [ ] The C++ workflow builds with `-DOMNICOPILOT_BUILD_BINDINGS=OFF`, so the bindings are never
      compiled in CI. Add a job with bindings ON and run the Python tests that import
      `_omnicopilot_cpp`.
- [ ] CI installs only `cmake ninja protobuf` and relies on CMake downloading Eigen, spdlog and
      GoogleTest from GitHub/GitLab; pin or vendor them if the CI network is restricted.
- [ ] `ruff check`, `ruff format --check` and `mypy python/omnicopilot/` pass. *Observed:* none of
      the new modules has been run through ruff or mypy.
- [ ] The README badges and clone URL point at a repository that exists.

## Reproducibility

- [ ] `python scripts/reproduce.py --list` matches the README experiment table.
- [ ] Seeds are explicit (`--seeds 0 1 2 3 4`) and at least 5 for every RL claim.
- [ ] Results JSON for every claim is archived (Kaggle output / release asset), with the exact
      `reproduce.py` command and git commit.
- [ ] `docs/setup.md` is accurate for a clean machine (Python version, how Kaggle builds the module).

## Reasoning layer

- [ ] Run `scripts/run_investigation_demo.py --llm-url ... --no-trigger` against a real model and
      archive the output; until then the investigation results are labelled stand-in, not LLM.
- [ ] The LLM client never sends data to an external service unless the user passes `--llm-url`;
      document which data goes into prompts (anomaly descriptions and world-model entities only).
