# Pauli propagation versus matrix product simulation of noisy kicked-Ising dynamics: an equal-memory comparison

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)
[![Continuous integration (CI)](https://github.com/pradeepdegalaroyal/pauli-vs-mps-noisy-kicked-ising-simulability/actions/workflows/ci.yml/badge.svg)](https://github.com/pradeepdegalaroyal/pauli-vs-mps-noisy-kicked-ising-simulability/actions/workflows/ci.yml)

## Abstract

We compare three classical representations of a noisy one-dimensional kicked-Ising circuit at equal stored
memory: sparse Pauli propagation with Top-K truncation, a Heisenberg-picture matrix product operator (MPO), and a
Schroedinger-picture matrix product density operator (MPDO). For a 12-qubit chain with an exact reference, a
noise strength and non-Clifford strength phase map (150 circuit instances) shows that matrix products need
less memory at low noise and large kick angle, whereas Pauli Top-K needs less once the depolarising
probability per layer reaches about 0.04. The advantage is modest (at most 0.73 decades of memory against the MPO,
1.23 against the MPDO), it reverses for non-unital noise, and the reference-free discarded-norm indicator picks the better
method in only 85 % (against the MPO) and 62 % (against the MPDO) of equal-memory pairs.

## Motivation

Experiments on noisy processors are increasingly checked by classical surrogates, and two families dominate:
tensor networks that truncate bond dimension, and Pauli propagation that truncates the operator's Pauli expansion.
Both exploit noise, but through different mechanisms (noise limits entanglement in one case and damps high-weight
Pauli strings in the other). Published comparisons use different circuits, observables and cost measures, so a
practitioner cannot tell from the literature which one to run for a given noise level and circuit.

## Research gap

Zhou et al., 2020, doi:10.1103/PhysRevX.10.041038, Noh et al., 2020, doi:10.22331/Q-2020-09-11-318 and
Cheng et al., 2021, doi:10.1103/PhysRevResearch.3.023005 establish matrix product simulation of noisy circuits.
Pauli propagation has a framework paper (Rudolph et al., 2026, doi:10.1103/6vd7-l9bn), average-case guarantees under
local noise (Angrisani et al., 2026, doi:10.1103/FB28-WLV2; González-García et al., 2025,
doi:10.22331/q-2025-05-05-1730) and competitive noiseless quench simulations (Begušić et al., 2025,
doi:10.1103/PRXQuantum.6.020302). The kicked-Ising experiment of Kim et al., 2023, doi:10.1038/s41567-022-01914-3
motivated both lines (Tindall et al., 2024, doi:10.1103/PRXQuantum.5.010308; Begušić et al., 2024,
doi:10.1126/sciadv.adk4321). A Scopus search (see `docs/RESEARCH_GAP.md`, 14 query groups) found no study that puts
Pauli propagation and matrix product operators or density operators on the same circuit, the same observable and the same
memory axis while the noise strength is varied.

## What is new here

* An equal-memory comparison, with an exact reference, of Pauli Top-K, Heisenberg MPO and Schroedinger MPDO built on one shared set of Pauli-transfer-matrix maps, so the representations are the only difference.
* A phase map over noise strength and non-Clifford strength, with memory-to-target as the metric and censoring and grid-floor effects handled explicitly.
* Ablations that expose where the ordering flips: noise channel (depolarising, dephasing, amplitude damping), integrability, Top-K versus weight cutoff, and chain length.
* A shot-limited zero-noise-extrapolation (ZNE) baseline and a pre-registered test (hypothesis H3) of whether the discarded norm can certify the choice without a reference; the test fails, which is reported.

## Hypotheses

Defined before the runs in `docs/RESEARCH_GAP.md`. Metric: memory M* needed for the maximum error of the
time series of the central-qubit magnetisation, cycles 1 to 10, to stay at or below 0.01.

| Hypothesis | Outcome |
|---|---|
| H1: a region of (p, θx) exists where Pauli Top-K needs less memory than matrix products, and elsewhere the reverse holds | **Supported**: Pauli wins in 16 of 30 cells against the MPO and 21 of 29 non-trivial cells against the MPDO; matrix products win by up to 1.39 decades at low noise |
| H2: the Pauli-favoured region is bounded by the kick angle and widens with noise | **Partly supported**: against the MPDO the crossover noise rises monotonically with θx (0, 0.005, 0.02, 0.02, 0.04); against the MPO it rises from 0.02 to 0.04 and then stays flat, and the θx = 0.15 row is decided at the grid floor |
| H3: the discarded-norm indicator picks the lower-error representation in at least 90 % of equal-memory pairs | **Falsified**: 85.3 % against the MPO (442 pairs) and 62.3 % against the MPDO (462 pairs) |
| H4: matching a noisy device within its shot resolution needs finite and much less memory than the ideal circuit | **Supported for the MPO and Pauli Top-K, weakly for the MPDO** (12-qubit simulation only) |

## Method

Circuit: open 12-qubit chain, all-zeros start, one Floquet cycle = ZZ layer with exactly Clifford angle π/2,
depolarising noise (probability p per qubit), kick layer Rx(θx)Rz(θz) with 15 % angle disorder, noise again. A seed
draws the kick disorder. Observable: Z on the central qubit, cycles 1 to 10. Every method evolves Pauli
coefficients with the same Pauli transfer matrices (PTMs); only the storage differs.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#ffffff', 'primaryTextColor': '#000000', 'primaryBorderColor': '#000000', 'lineColor': '#000000', 'secondaryColor': '#ffffff', 'tertiaryColor': '#ffffff', 'background': '#ffffff', 'noteBkgColor': '#ffffff', 'noteTextColor': '#000000', 'actorBkg': '#ffffff', 'actorBorder': '#000000', 'actorTextColor': '#000000', 'signalColor': '#000000', 'signalTextColor': '#000000', 'labelBoxBkgColor': '#ffffff', 'labelTextColor': '#000000', 'clusterBkg': '#ffffff', 'clusterBorder': '#000000'}}}%%
stateDiagram-v2
    state "Draw circuit: kick angles from the seed, noise rate p" as S1
    state "Build Pauli transfer matrices for ZZ gate, kicks and noise" as S2
    state "Exact reference: dense Pauli vector, or light-cone window for long chains" as S3
    state "Run truncated simulators at memory level m: Pauli Top-K, matrix product operator, matrix product density operator, weight cutoff" as S4
    state "Next level: larger K or bond dimension chi, until error is at most 1e-4 or the grid ends" as S5
    state "Save chunk file with trajectories, memory and discarded norm" as S6
    state "Memory-to-target tables and phase map" as S7
    state "Figures, headline numbers and hypothesis tests" as S8
    [*] --> S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S4 --> S5
    S5 --> S4
    S5 --> S6
    S6 --> S7
    S7 --> S8
    S8 --> [*]
```

Legend: K = number of Pauli strings kept; chi = bond dimension; a chunk is one circuit instance with every method and
memory level, stored as a JavaScript Object Notation (JSON) file so interrupted runs resume.

| Representation | Picture | Stored object | Truncation | Memory unit |
|---|---|---|---|---|
| Pauli Top-K | Heisenberg | Pauli strings | keep K largest coefficients after every gate | 2 words per string |
| Heisenberg MPO (baseline) | Heisenberg | matrix product operator, local dimension 4 | bond dimension by singular value decomposition (SVD) | tensor entries |
| Schroedinger MPDO (baseline) | Schroedinger | matrix product density operator | bond dimension | tensor entries |
| Pauli weight cutoff (ablation) | Heisenberg | Pauli strings | drop strings above weight w | 2 words per string |

Reference: dense Pauli-vector evolution for 12 qubits (agrees with an independent density-matrix code to about 1e-15
in the tests); for longer chains at depth 6 the exact light-cone window of 13 sites. Metric: M*(ε) as defined above,
with censoring at 4×10⁶ words when the grid never reaches the target and a common floor of 256 words. Quantum
baseline: a noisy device emulated by shot noise with Richardson ZNE at noise scales 1, 1.5, 2 (closed-form bias and
variance). Details: `docs/METHOD.md`.

## System architecture

![Equal-memory simulator comparison pipeline](docs/architecture.png)

Editable source: [docs/architecture.drawio](docs/architecture.drawio) (open it in draw.io).

## Results

All numbers below are read from `results/` (tables in comma-separated values (CSV) and JSON format).
Mean over 5 seeds; M* in stored words.

### Phase map

![Phase map](figures/fig1_phase_map.png)

*Figure 1. Blue: Pauli Top-K needs less memory; orange: the matrix product method does. Matrix products win at low noise and
large kick angle; Pauli Top-K wins from p ≈ 0.04.* Many blue cells at small θx are lower bounds because Pauli Top-K already
succeeds at the smallest grid point (256 words).

Mean M* at depth 10, target 0.01 (`results/memory_to_target.csv`):

| θx | p | Heisenberg MPO | Schroedinger MPDO | Pauli Top-K |
|---|---|---|---|---|
| 0.5 | 0 | 15 699 | 12 832 | 78 643 |
| 0.5 | 0.02 | 3 018 | 8 736 | 8 192 |
| 0.5 | 0.04 | 1 549 | 3 411 | 819 |
| 0.75 | 0 | 57 888 | 1 801 850 | 734 003 |
| 0.75 | 0.04 | 1 376 | 5 766 | 1 434 |
| 1.0 | 0.01 | 18 669 | 205 344 | 419 430 |
| 1.0 | 0.04 | 3 565 | 17 440 | 1 638 |
| 1.0 | 0.08 | 1 094 | 4 486 | 256 |

Crossover noise above which Pauli Top-K needs less memory for all larger p (`results/headline.json`):

| θx | 0.15 | 0.3 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| versus MPO | none | 0.02 | 0.04 | 0.04 | 0.04 |
| versus MPDO | 0 | 0.005 | 0.02 | 0.02 | 0.04 |

Seed-level, Pauli Top-K needs less memory than the MPO in 47.3 % of 150 circuit instances and than the MPDO in
69.4 % of 144. Largest advantages: 0.73 decades over the MPO (θx = 0.3, p = 0.04) and 1.23 over the MPDO
(θx = 1.0, p = 0.08); largest disadvantage against the MPO: 1.39 decades.

### Error against memory, depth and noise

![Error against memory](figures/fig2_error_vs_memory.png)

*Figure 2. At the same storage, Pauli Top-K leads at θx = 0.3, p = 0.02 but trails the MPO by about one order of
magnitude in error at θx = 0.75 without noise.*

![Depth and noise](figures/fig3_depth_noise.png)

*Figure 3. Memory to reach error 0.01 saturates with depth on the finite chain and falls with noise for every method.*

### Ablations

![Ablation bars](figures/fig4_ablation_bars.png)

*Figure 4. The ordering depends on the noise channel and on integrability.*

| Setting (θx = 0.5, p = 0.02, depth 10) | MPO | MPDO | Pauli Top-K |
|---|---|---|---|
| depolarising, θz = 0 | 3 018 | 8 736 | 8 192 |
| dephasing | 5 750 | 7 994 | 16 384 |
| amplitude damping (non-unital) | 13 958 | 9 990 | 314 573 |
| depolarising, θz = 0.3 | 12 218 | 5 766 | 9 830 |
| depolarising, θz = 0.6 | 9 734 | 4 691 | 3 277 |

Non-unital noise removes Pauli propagation's advantage (about 22 times the MPO's memory), and breaking integrability
with θz = 0.6 reverses the MPO-versus-Pauli order seen at θz = 0.

![Weight cutoff](figures/fig5_weight_vs_topk.png)

*Figure 5. Ranking by coefficient (Top-K) is never worse than cutting by Pauli weight at equal memory.*

Weight cutoff against Top-K (`results/weight_ablation.csv`, target 0.032): at θx = 0.3, p = 0.01 the weight cut needs
2 170 words and Top-K 512; at θx = 0.75, p = 0.04, 1 266 versus 307; at θx = 0.75, p = 0.01 the weight cut never reaches
the target with w ≤ 6 (censored).

### Chain length

![Scaling in n](figures/fig6_scaling_n.png)

*Figure 6. Heisenberg memory is flat in the number of qubits n (light cone); Schroedinger memory grows.*

At depth 6, θx = 0.5, p = 0.02, going from 8 to 24 qubits the MPDO's M* grows from 1 875 to 21 024 words while the MPO
stays at 893 to 1 301 and Pauli Top-K at 717 to 1 024 (`results/memory_to_target.csv`).

### Quantum baseline

![ZNE baseline](figures/fig7_zne_baseline.png)

*Figure 7. At depth 10 the extrapolated device estimate is dominated by bias, not shot noise.*

At θx = 0.5, p = 0.02 and 10⁴ shots per noise level the ZNE root-mean-square error (RMSE) is 0.281 (bias −0.261,
shot standard deviation 0.103), against 0.565 for the unmitigated device (`results/zne_baseline.csv`). The best
case in the grid (p = 0.005, 10⁵ shots) is 0.033. On the ideal circuit, 62 000 to 66 000 stored words give classical
errors of 3.4×10⁻⁴ (MPO), 8.1×10⁻⁴ (MPDO) and 8.0×10⁻³ (Pauli Top-K). Matching the noisy device within its 10⁴-shot
resolution at p = 0.02 needs 3 018 (MPO), 8 192 (Pauli) and 8 736 (MPDO) words, against 15 699, 78 643 and 12 832 for the
ideal circuit. This is a simulation-level statement for 12 qubits, which is exactly simulable.

### Reference-free certification

![Indicator](figures/fig8_indicator.png)

*Figure 8. The accumulated discarded norm correlates with the true error (Spearman rank correlation 0.87 for the MPO and
MPDO, 0.78 for Pauli Top-K) but is not comparable across representations.*

Choosing the representation with the smaller indicator at equal memory is right in 85.3 % of pairs against the MPO
(98.6 % at a budget of 10⁵ words, 70.9 % at 3×10³) and 62.3 % against the MPDO, below the 90 % goal (H3).

## Discussion

The result is a boundary, not a winner. Matrix products are the better default when noise is weak and the circuit is
strongly non-Clifford, because Pauli strings proliferate while operator entanglement stays moderate. Once the
depolarising probability reaches about 0.04 per layer, damping of high-weight strings leaves a short list of
important strings and Top-K wins, by up to a factor of about five against the MPO. Negative and cautionary findings:
the margins are modest; many Pauli wins at small θx or large p are lower bounds set by the grid floor; the
crossover noise is not sharply resolved on the six-point noise grid; amplitude damping, which Pauli propagation theory
treats separately, is a clear weak spot; the discarded norm is not a reliable cross-method referee; and
weight-based truncation is dominated by coefficient-based truncation.

## Limitations

* Simulation only: 12 qubits for the full map, light-cone-exact references for longer chains at depth 6. No hardware or quantum-advantage claim.
* One geometry (open chain), one observable (central Z), and a Clifford ZZ angle. Two-dimensional lattices (the heavy-hex case) are not covered.
* Memory is the comparison axis. Wall-clock times are not compared (the Pauli code ran on the graphics processing unit (GPU), the matrix product code on the central processing unit (CPU)).
* Truncation heuristics are standard but untuned: Top-K after every gate and plain SVD truncation without variational refinement.
* The ZNE baseline is emulated (exact noisy means plus shot noise, ideal noise scaling) and was run for 3 seeds.
* Five seeds vary only kick-angle disorder; the grid is 5 kick angles by 6 noise values.

## Future work

On real hardware the noise channel is not an exact depolarising model: learned Pauli-channel estimates (for example
from tensor-network noise characterisation) could be fed into all three representations. A router that runs a cheap
pre-screen of Pauli weight decay before choosing a representation, observable-aware Top-K truncation, and
two-dimensional lattices with belief-propagation tensor networks would test whether the boundary found here survives at
the 100-qubit scale used in experiments.

## Related work by the author

* [noise-aware-mpdo-bond-dimension-trotter-quench](https://github.com/pradeepdegalaroyal/noise-aware-mpdo-bond-dimension-trotter-quench): noise-aware matrix product density operators for a Trotterised Ising quench.
* [sequential-mps-circuit-noise-susceptibility](https://github.com/pradeepdegalaroyal/sequential-mps-circuit-noise-susceptibility): noise susceptibility of sequential matrix product state circuits.

## Reproducibility

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m pytest -q                              # 15 tests, about 1.5 minutes
python experiments/run_all.py --quick            # smoke run in a temporary directory, about 1 minute
python experiments/run_all.py                    # full study (resumable); rerun to continue after an interruption
python experiments/run_all.py --stage analyze    # rebuild tables and figures from results/chunks
```

Hardware used: Windows 11 laptop, NVIDIA RTX 5050 Laptop GPU (memory fraction capped at 60 %), 6 threads, Python 3.11.9,
torch 2.11, numpy 2.2.6, scipy 1.17.1. Compute: 240 chunks, 4.55 hours of summed chunk time (150 main chunks 3.02 hours;
longest chunk 208 s), plus 75 exact noise-scaling runs for the ZNE baseline. Continuous integration runs the tests and
the quick run on the central processing unit.

## Project structure

```
src/floquet_simcost/   model.py (circuit, PTMs, noise), dense.py (exact reference), pauli.py (Top-K and weight cut),
                       mps.py (MPO and MPDO), zne.py + zne_study.py (device baseline), study.py (resumable chunks),
                       analysis.py + headline.py + report.py (tables, hypothesis tests, figures), plan.py (grids)
experiments/run_all.py one command for everything (--quick for the smoke run)
tests/                 simulators against an independent density-matrix code, chunks, analysis
results/               chunks/*.json (raw), memory_to_target.csv, phase_summary.csv, headline.json, zne_baseline.csv ...
figures/               fig1 to fig8 (200 dpi)
docs/                  RESEARCH_GAP.md, METHOD.md, architecture.json
```

## Citation

```bibtex
@software{chenchupradeep2026paulimps,
  author  = {Degala Chenchupradeep},
  title   = {Pauli propagation versus matrix product simulation of noisy kicked-Ising dynamics: an equal-memory comparison},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/pradeepdegalaroyal/pauli-vs-mps-noisy-kicked-ising-simulability},
  license = {MIT}
}
```

MIT license (`LICENSE`). See also `CITATION.cff`.
