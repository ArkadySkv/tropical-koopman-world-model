# Tropical Minkowski World Models & Simplicial Swarm Planning
Sub-millisecond 4D multi-agent trajectory world modeling and motion planning on the idempotent semifield $(\mathbb{R} \cup \{-\infty\}, \max, +)$, combining Minkowski extreme-ray generator bundles, Freudenthal simplicial lattice swarm contraction, tropical road lane tangent chambers, and a lock-free FP16 warp-reduced CUDA rollout kernel (`csrc/tropical_v3_fused.cu`).

## Benchmark Results on nuPlan-mini (5,120 Scenarios, 3.0s Horizon @ 10Hz, RTX 4070 Ti)

| Method | Map Guidance | Ego ADE (m) | Ego FDE (m) | All-Agent ADE (m) | Latency (ms) |
|---|---|---|---|---|---|
| Physics Baseline: Constant Velocity | No | 8.125 | 15.793 | 1.256 | 0.796 |
| Autoregressive Residual MLP | No | 1.887 | 4.545 | 0.666 | 2.072 |
| Kinematic Matrix Deep Koopman ($O(d^2)$) | Yes | 1.647 | 5.505 | 0.493 | 1.811 |
| SOTA: VectorNet Multi-Agent Transformer ($O(N^2)$) | Yes | 1.332 | 5.278 | 0.434 | 2.445 |
| Neg-Control 1: Bitwise $O(1)$ XOR Overlay | No | 5.416 | 10.514 | 11.981 | 1.988 |
| Neg-Control 2: Heading-Rotating Agent Charts (E) | Yes | 6.740 | 13.165 | 1.520 | 4.477 |
| Neg-Control 3: Translation-Only Agent Charts (F) | Yes | 6.311 | 12.584 | 1.085 | 5.358 |
| Neg-Control 4: Hard-Argmin Complex Frenet (H) | Yes | 1.609 | 5.446 | 0.478 | 1.100 |
| Neg-Control 5: Soft-Fan Complex Frenet (H+) | Yes | 1.712 | 5.633 | 0.497 | 1.194 |
| Neg-Control 6: Mahalanobis Swarm (Zenodo 25177879) | Yes | 1.484 | 5.236 | 0.460 | 1.162 |
| Ours (Approach C): Map-Free ZigZag + FP16 CUDA | No | 1.549 | 4.961 | 0.449 | 0.820 |
| Ours (Approach D+): Minkowski 8-Gen + Map CUDA | Yes | 1.397 | 4.995 | 0.450 | 1.136 |

## Repository Structure
- `csrc/tropical_v3_fused.cu` — custom lock-free FP16 CUDA kernel with `__shfl_xor_sync` warp butterfly reductions.
- `models/` — `MinkowskiTropicalBundleWorldModel`, `TropicalAtlasWorldModel`, and SOTA baselines (`VectorNetTransformerPlanner`, `RectifiedFlowPlanner`, `MapMatrixDeepKoopman`).
- `scripts/` — zero-dependency SQLite/GPKG extractors (`extract_nuplan_trajectories.py`, `extract_nuplan_lanes.py`), isolated benchmarks, and figure generators (`build_paper_artifacts.py`).
- `DECISIONS.md` & `MATH_PAPER.md` — formal mathematical derivations and complete negative controls audit.
- `paper/` — LaTeX manuscript (`main.tex` + `references.bib`), 300 DPI vector figures (PDF & PNG), and Zenodo preprint PDF.

## Quickstart & Reproduction
```bash
# 1. Extract trajectories and UTM road lanes from nuPlan-mini
python3 scripts/extract_nuplan_trajectories.py
python3 scripts/extract_nuplan_lanes.py

# 2. Run map-free ablation & custom FP16 CUDA kernel benchmark
PYTHONPATH=. python3 scripts/run_all_approaches_isolated.py

# 3. Run full SOTA map-guided benchmark & Approach D+
PYTHONPATH=. python3 scripts/run_final_sota_trilogy_benchmark.py
PYTHONPATH=. python3 scripts/train_approach_d_plus.py

# 4. Build paper figures, docs, notebook, and Zenodo PDF preprint
python3 scripts/build_paper_artifacts.py
python3 scripts/generate_zenodopdf.py

# 5. Compile the LaTeX manuscript (requires pdflatex + bibtex)
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex

