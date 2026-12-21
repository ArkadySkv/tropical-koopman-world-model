# Tropical Minkowski World Models & O(1) Active-Support Tropical MPC

[![Part I DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25455481.svg)](https://doi.org/10.5281/zenodo.25455481)
[![Part II DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25488036.svg)](https://doi.org/10.5281/zenodo.25488036)
[![License: MIT](https://shields.io)](LICENSE)

Sub-millisecond 4D multi-agent trajectory forecasting and sub-microsecond closed-loop autonomous driving on the idempotent semifield $(\mathbb{R} \cup \{-\infty\}, \max, +)$, combining Minkowski extreme-ray generator bundles, Carathéodory $O(1)$ active-ray routing, Freudenthal simplicial lattice swarm contraction, barycentric road-lane simplices, and custom lock-free `FP16` CUDA kernels.

- **Part I (4D Multi-Agent Trajectory Forecasting):** *Tropical Minkowski World Models: Sub-Millisecond 4D Multi-Agent Trajectory Forecasting via Warp-Fused Max-Plus CUDA Kernels* — [Zenodo Preprint (`DOI: 10.5281/zenodo.25455481`)](https://doi.org)
- **Part II ($O(1)$ Closed-Loop Motion Planning):** *O(1) Active-Support Tropical Model Predictive Control: Sub-Microsecond Closed-Loop Autonomous Driving via Carathéodory Ray Routing and Max-Plus Residuation* — [Zenodo Preprint (`DOI: 10.5281/zenodo.25488036`)](https://doi.org/10.5281/zenodo.25488036) (`part2_closed_loop_o1/`)

---

## 1. Part I Benchmarks: 4D Multi-Agent Trajectory Forecasting (`nuPlan-mini`, 1,024 Unseen Scenarios, 3.0s @ 10Hz, RTX 4070 Ti)

Evaluated across `nuPlan-mini` Trajectory Logs ($5,120$ scenarios across 4 cities) and `nuPlan-Maps-v1.0` HD Vector Maps ($11,300$ UTM-projected lane centerlines) under matched `FP32` and `FP16` (AMP) precisions:

| Method | Map | Prec. | Ego ADE (m) | Ego FDE (m) | All-Agent ADE (m) | Latency (ms) |
|---|---|---|---|---|---|---|
| Physics Baseline: Constant Velocity | No | FP32 | 8.125 | 15.793 | 1.256 | 0.796 |
| Autoregressive Residual MLP | No | FP32 | 1.887 | 4.545 | 0.666 | 2.072 |
| Rectified Flow Matching Planner | Yes | FP32 | 8.125 | 15.791 | 1.261 | 0.581 |
| Kinematic Matrix Deep Koopman ($O(d^2)$) | Yes | FP32 | 1.647 | 5.505 | 0.493 | 1.864 |
| Kinematic Matrix Deep Koopman (AMP) | Yes | FP16 | 1.647 | 5.505 | 0.493 | 2.036 |
| SOTA: VectorNet Multi-Agent Transformer ($O(N^2)$) | Yes | FP32 | **1.332** | 5.278 | **0.434** | 2.468 |
| SOTA: VectorNet Multi-Agent Transformer (AMP) | Yes | FP16 | **1.332** | 5.278 | **0.434** | 1.423 |
| Neg-Control 1: Bitwise $O(1)$ XOR Overlay | No | FP32 | 5.416 | 10.514 | 11.981 | 1.988 |
| Neg-Control 2: Heading-Rotating Agent Charts (E) | Yes | FP32 | 6.740 | 13.165 | 1.520 | 4.477 |
| Neg-Control 3: Translation-Only Agent Charts (F) | Yes | FP32 | 6.311 | 12.584 | 1.085 | 5.358 |
| Neg-Control 4: Hard-Argmin Complex Frenet (H) | Yes | FP16 | 1.609 | 5.446 | 0.478 | 1.100 |
| Neg-Control 5: Multi-Segment Soft Frenet (H+) | Yes | FP16 | 1.712 | 5.633 | 0.497 | 1.194 |
| Neg-Control 6: Mahalanobis Swarm (`Zenodo 25177879`) | Yes | FP16 | 1.484 | 5.236 | 0.460 | 1.162 |
| Ablation: Approach D+ ($R = 4$ Extreme Rays) | Yes | FP16 | 1.427 | 5.150 | 0.454 | 0.883 |
| Ablation: Approach D+ ($R = 16$ Extreme Rays) | Yes | FP16 | 1.423 | 5.131 | 0.440 | 1.714 |
| **Ours (Approach C): Map-Free ZigZag + FP16 CUDA** | **No** | **FP16** | 1.549 | **4.961** | 0.449 | **0.820** |
| **Ours (Approach D+): Minkowski $R=8$ + Map CUDA** | **Yes** | **FP16** | 1.397 | 4.995 | 0.450 | 1.139 |

---

## 2. Part II Benchmarks: Strict $O(1)$ Scaling & Closed-Loop Autonomous Driving — [Zenodo Preprint (`DOI: 10.5281/zenodo.25488036`)](https://doi.org/10.5281/zenodo.25488036) (`part2_closed_loop_o1/`)

### A. Strict $O(1)$ Latent Dimension Scaling ($B = 1,024$ Scenarios $\times 30$ Steps, RTX 4070 Ti)

| Latent Dim $D$ | Matrix Koopman $O(D^2)$ | Part I Tropical $O(DR)$ | Part II Carathéodory $O(1)$ | Speedup vs. Koopman |
|---|---|---|---|---|
| $D = 256$ | 0.1744 ms | 1.0304 ms | **0.0928 ms** | 1.9$\times$ |
| $D = 512$ | 0.4607 ms | 1.7858 ms | **0.0947 ms** | 4.9$\times$ |
| $D = 1024$ | 1.1736 ms | 2.6641 ms | **0.0932 ms** | 12.6$\times$ |
| $D = 2048$ | 3.7421 ms | 5.1566 ms | **0.0976 ms** | 38.4$\times$ |
| $D = 4096$ | 13.0716 ms | 24.6011 ms | **0.0953 ms** | **137.1$\times$** |

### B. Closed-Loop Receding-Horizon Simulation ($1,024$ Scenarios, $30$ Steps @ $10\text{ Hz}$, $128$ Homotopy Branches)

| Method | Map | No-Collision | Drivable Area | Route Progress | Composite `CLS-NR` | Replanning Latency / Scene |
|---|---|---|---|---|---|---|
| Urban Driver (`CoRL 2021`) | Yes | — | — | — | 53.00 | 64,000 $\mu$s |
| GC-PGP (`2023`) | Yes | — | — | — | 59.00 | 100,000 $\mu$s |
| PlanCNN (`2022`) | Yes | — | — | — | 73.00 | 43,000 $\mu$s |
| IDM (Rule-Based Baseline) | Yes | — | — | — | 76.00 | 27,000 $\mu$s |
| PDM-Closed (`CoRL 2023`) | Yes | ~98.5% | ~97.0% | ~94.0% | **93.00** | 91,000 $\mu$s |
| **Ours (II-E): Map-Free Unimodal ($D=2048$)** | **No** | 93.85% | **97.03%** | 64.58% | 70.69 | 1.66 $\mu$s |
| **Ours (II-F): Map-Free Multi-Modal ($D=16384$)** | **No** | 96.09% | 91.61% | 89.75% | **77.78** | 1.52 $\mu$s |
| **Ours (II-E): Map-Guided Champion ($D=2048$)** | **Yes** | **98.44%** | 96.77% | **96.55%** | **90.94** | **0.87 $\mu$s** |

---

### C. Zero-Shot Cross-Dataset Validation (`nuScenes v1.0-mini`, 334 Windows) & End-to-End SOTA

| Method | Regime | No-Collision / Safe | Latency / Scene |
|---|---|---|---|
| UniAD (`CVPR 2023`) | Open-Loop | 99.69% | 555,000 $\mu$s |
| VAD (`ICCV 2023`) | Open-Loop | 99.78% | 222,000 $\mu$s |
| SparseDrive (`2024`) | Open-Loop | 99.90% | 111,000 $\mu$s |
| Neg-Control: Disabling BCOQ Residuation | Closed-Loop | 89.82% | 0.94 $\mu$s |
| **Ours: Zero-Shot $O(1)$ Tropical MPC** | **Closed-Loop** | **100.00%** | **5.98 $\mu$s** |

---

## 3. Repository Structure

- `csrc/tropical_v3_fused.cu` — Part I lock-free `FP16` CUDA kernel with `__shfl_xor_sync` warp butterfly reductions.
- `models/` — `MinkowskiTropicalBundleWorldModel`, `TropicalAtlasWorldModel`, and SOTA baselines (`VectorNetTransformerPlanner`, `RectifiedFlowPlanner`, `MapMatrixDeepKoopman`).
- `scripts/` — SQLite/GPKG data extractors (`extract_nuplan_trajectories.py`, `extract_nuplan_lanes.py`), isolated benchmarks, `FP16`/`FP32` rebuttal checks (`run_rebuttal_checks.py`), and figure generators (`build_paper_artifacts.py`).
- `paper/` — 300 DPI vector figures.
- `part2_closed_loop_o1/` — Part II $O(1)$ Carathéodory active-support CUDA kernels (`csrc/tropical_o1_support.cu`, `csrc/tropical_champion_mpc.cu`), closed-loop simulation scripts (`bench_o1_scaling.py`, `run_champion_closed_loop.py`, `run_multimodal_mapfree_and_fig4.py`, `eval_nuscenes_and_negatives.py`), 300 DPI figures
- `MATH_PAPER.md` — formal mathematical derivations across tropical semifields and max-plus convex cones.

---

## 4. Quickstart & Reproduction

```bash
# 1. Extract trajectories and UTM road lanes from nuPlan-mini
python3 scripts/extract_nuplan_trajectories.py
python3 scripts/extract_nuplan_lanes.py

# 2. Part I: Run open-loop benchmarks, matched FP16 baselines & R-ray ablations
PYTHONPATH=. python3 scripts/run_all_approaches_isolated.py
PYTHONPATH=. python3 scripts/run_final_sota_trilogy_benchmark.py
PYTHONPATH=. python3 scripts/run_rebuttal_checks.py

# 3. Part II: Run strict O(1) scaling benchmark (D=256..4096) & closed-loop nuPlan CLS evaluation
python3 part2_closed_loop_o1/scripts/bench_o1_scaling.py
python3 part2_closed_loop_o1/scripts/run_champion_closed_loop.py
python3 part2_closed_loop_o1/scripts/run_multimodal_mapfree_and_fig4.py
python3 part2_closed_loop_o1/scripts/eval_nuscenes_and_negatives.py`, `eval_nuscenes_and_negatives.py

```

## Citation
```bibtex
@misc{skvortsov2026part1,
  author       = {Skvortsov, Arkadii O.},
  title        = {Tropical Minkowski World Models: Sub-Millisecond 4D Multi-Agent Trajectory Forecasting via Warp-Fused Max-Plus CUDA Kernels},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25455481},
  url          = {https://doi.org}
}

@misc{skvortsov2026part2,
  author       = {Skvortsov, Arkadii O.},
  title        = {O(1) Active-Support Tropical Model Predictive Control: Sub-Microsecond Closed-Loop Autonomous Driving via Carath{\'e}odory Ray Routing and Max-Plus Residuation},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25488036},
  url          = {https://doi.org/10.5281/zenodo.25488036}
}
```
