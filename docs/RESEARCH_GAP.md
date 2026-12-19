# Research gap

## State of the art

Classical simulation of noisy quantum dynamics has two mature families. **Tensor networks** store the
state (matrix product state, MPS) or the density operator (matrix product density operator, MPDO) and
truncate the bond dimension. Zhou et al., 2020, doi:10.1103/PhysRevX.10.041038 showed that the fidelity of a
truncated MPS tracks the fidelity of a noisy device; Noh et al., 2020, doi:10.22331/Q-2020-09-11-318 and
Cheng et al., 2021, doi:10.1103/PhysRevResearch.3.023005 showed that noise makes one-dimensional random
circuits easier for MPDO methods. The kicked-Ising experiment of Kim et al., 2023,
doi:10.1038/s41567-022-01914-3 was answered by tensor-network simulations
(Tindall et al., 2024, doi:10.1103/PRXQuantum.5.010308; Begušić et al., 2024, doi:10.1126/sciadv.adk4321).
**Pauli propagation** instead evolves the observable in the Heisenberg picture and keeps the Pauli strings with
the largest coefficients or the lowest weight. It is now a documented framework
(Rudolph et al., 2026, doi:10.1103/6vd7-l9bn) with average-case guarantees for noisy circuits
(Angrisani et al., 2026, doi:10.1103/FB28-WLV2; González-García et al., 2025, doi:10.22331/q-2025-05-05-1730),
an error bound in terms of operator complexity (Shao et al., 2026, doi:10.1038/s42005-026-02789-z), and
demonstrations that it competes with tensor networks on noiseless quench dynamics
(Begušić et al., 2025, doi:10.1103/PRXQuantum.6.020302).

## Related work

Roles are assigned by the author of this study (the supplied literature set contained no work on this topic);
every entry was returned by the Scopus queries listed below. "Not covered" is judged from the abstract.

| Paper | Year | Role | What it does | What it does NOT cover |
|---|---|---|---|---|
| Zhou et al., doi:10.1103/PhysRevX.10.041038 | 2020 | landmark | MPS truncation fidelity as a model of device noise | Heisenberg-picture or Pauli-string storage; local-observable error at fixed memory |
| Noh et al., doi:10.22331/Q-2020-09-11-318 | 2020 | landmark | Efficient 1D noisy random-circuit simulation with MPDO | Structured Floquet circuits; comparison with Pauli propagation |
| Cheng et al., doi:10.1103/PhysRevResearch.3.023005 | 2021 | landmark | MPDO for dephasing, depolarising, amplitude damping; plain MPS fails | Observable-level, equal-memory comparison with Pauli methods |
| Kim et al., doi:10.1038/s41567-022-01914-3 | 2023 | landmark | Mitigated 127-qubit kicked-Ising expectation values | Classical cost as a function of noise strength |
| Giurgica-Tiron et al., doi:10.1109/QCE49297.2020.00045 | 2020 | landmark | Digital zero-noise extrapolation (ZNE) | Comparison with classical simulation memory |
| Tindall et al., doi:10.1103/PRXQuantum.5.010308 | 2024 | recent | Belief-propagation tensor network for the heavy-hex kicked Ising | Noise sweep; Pauli-string baseline |
| Begušić et al., doi:10.1126/sciadv.adk4321 | 2024 | recent | Sparse Pauli dynamics and tensor networks beat the experiment | Tunable noise strength; equal-memory phase map |
| Begušić et al., doi:10.1103/PRXQuantum.6.020302 | 2025 | recent | Sparse Pauli dynamics competes with tensor networks in 1D-3D | Noisy channels (noiseless quenches) |
| Angrisani et al., doi:10.1103/FB28-WLV2 | 2026 | recent | Polynomial-time Pauli propagation for any local noise, average case | Tensor-network comparison; structured (non-random) circuits |
| González-García et al., doi:10.22331/q-2025-05-05-1730 | 2025 | recent | Pauli-path simulability conditions for Clifford+T under noise | Matrix product baselines |
| Shao et al., doi:10.1038/s42005-026-02789-z | 2026 | recent | Top-K Pauli truncation error from operator stabilizer Rényi entropy | Noise; comparison with matrix product operators |
| Niroula et al., doi:10.1103/qsmz-9kkh | 2025 | recent | Robustness thresholds of probabilistic error cancellation and tensor-network mitigation | Cost of the classical simulation itself |
| Rudolph et al., doi:10.1103/6vd7-l9bn | 2026 | review | Framework paper for Pauli propagation | Systematic comparison with tensor networks under noise |
| Cai et al., doi:10.1103/RevModPhys.95.045005 | 2023 | review | Survey of quantum error mitigation | Classical-simulation memory as a benchmark |
| Lerose et al., doi:10.1103/PhysRevB.104.035137 | 2021 | adjacent | Temporal entanglement of the influence matrix | Noisy circuits; Pauli representation |
| Li et al., doi:10.1103/4kyq-n8jb | 2026 | adjacent | Low-weight Pauli propagation as a variational initialiser | Accuracy against tensor networks as noise varies |

## Gap

Pauli propagation and tensor networks are each used to challenge noisy-device results, but they are rarely
put on the same footing. Reported comparisons use different circuits, different observables and different
cost measures (seconds, bond dimension, number of Pauli paths), and the noise rate enters only as a proof
assumption or a fixed device value. Two questions are therefore open: **(i)** at *equal stored memory*, which
representation reaches a given error on a local observable, as the noise strength and the non-Clifford
strength of a kicked-Ising circuit are varied? **(ii)** Can a cheap, reference-free quantity (the discarded
norm) tell which representation to trust?

**Novelty in one sentence:** a controlled, exact-reference, equal-memory phase map of noise strength against
non-Clifford strength that locates where Pauli propagation, Heisenberg-picture matrix product operators and
Schroedinger-picture MPDO each win, with a shot-limited ZNE device as the quantum baseline.

## Hypotheses and success metric

Setting: open chain of 12 qubits, Floquet kicked Ising with Clifford ZZ gates (the Kim et al. regime),
initial state all zeros, observable Z on the central qubit, depth up to 10 cycles, depolarising probability p
per qubit per layer; 5 random circuit instances (seeds).

* **Metric.** M*(ε) = smallest peak number of stored real/integer words for which the maximum absolute
  error of the time series of the observable, over cycles 1..T, stays at or below ε, for every larger
  memory on the grid as well. Primary target ε = 0.01 (= 1/√10⁴, the statistical resolution of 10⁴ shots).
  Cells whose exact signal stays below ε are labelled trivial (a zero predictor already succeeds).
* **H1 (crossover).** There is a non-trivial region of (p, θx) where M*(Pauli Top-K) < M*(matrix product);
  outside it matrix products need less memory. *Falsified* if Pauli Top-K never wins in a non-trivial cell, or
  if it wins everywhere.
* **H2 (mechanism).** The Pauli-favoured region is bounded by the kick angle θx (non-Clifford strength) and
  grows with p. *Falsified* if the boundary is independent of p.
* **H3 (certification).** The accumulated discarded-norm fraction, which needs no reference solution, picks
  the lower-error representation at equal memory in at least 90 % of cases. *Falsified* below 90 %.
* **H4 (quantum baseline).** The memory M*(1/√S) needed to match a noisy device within its S-shot statistical
  resolution is finite and small compared with the memory needed to reproduce the ideal circuit.

## Scope and honesty

This is a simulation study on 12 qubits (exact reference by dense Pauli-vector evolution) with an exact
light-cone reference for longer chains at depth 6. It makes no hardware or quantum-advantage claim.

## Scopus queries used

1. `TITLE-ABS-KEY("matrix product state" AND "truncation" AND "noisy" AND "quantum circuit" AND "simulation")`
2. `TITLE-ABS-KEY("tensor network" AND "error mitigation")` (cited, recent)
3. `TITLE-ABS-KEY("kicked Ising" AND "tensor network")`
4. `TITLE-ABS-KEY("Pauli propagation")` (relevance, recent)
5. `TITLE-ABS-KEY("Pauli propagation" AND ("matrix product" OR "tensor network"))` – gap check
6. `TITLE-ABS-KEY("Pauli propagation" AND noise AND ("matrix product operator" OR TEBD OR "tensor network"))` (TEBD = time-evolving block decimation) – 0 results
7. `TITLE-ABS-KEY("Pauli" AND ("matrix product operator" OR "matrix product state") AND "memory" AND "noisy" AND "Heisenberg picture")` – 0 results
8. `TITLE-ABS-KEY("Heisenberg picture" AND "matrix product operator" AND "noisy")` – 0 results
9. `TITLE-ABS-KEY("noisy random quantum circuits" AND "one dimension" AND "classical simulation")`
10. `TITLE-ABS-KEY("limits" AND "simulation of quantum computers" AND "matrix product")`
11. `TITLE-ABS-KEY("sparse Pauli dynamics")`; `TITLE-ABS-KEY("noisy quantum circuits" AND "classical algorithm" AND "Pauli")`
12. `TITLE-ABS-KEY("operator entanglement" AND "noise" AND "matrix product")`
13. `TITLE-ABS-KEY("zero-noise extrapolation")`; `TITLE-ABS-KEY("error mitigation" AND "quantum computers" AND "review")`
14. `TITLE-ABS-KEY("classical simulability" AND "noisy" AND "phase transition")`; `TITLE-ABS-KEY("noise-induced" AND "classically simulable" AND "quantum circuits")` – no relevant hits

Queries 5-8 show no study that compares Pauli propagation with matrix product operators or density operators
on noisy circuits at equal memory.
