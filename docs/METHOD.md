# Method

## Circuit family

Open chain of n qubits, initial state |0...0>. One Floquet cycle is

1. a ZZ layer, exp(-i θJ_i Z_i Z_(i+1) / 2) on every bond, with θJ = π/2 (Clifford, the regime of the
   127-qubit kicked-Ising experiment) and no disorder;
2. depolarising noise of probability p on every qubit;
3. a kick layer Rx(θx_i) Rz(θz_i) on every qubit, angles θ·(1 + 0.15 u), u uniform in [-1, 1];
4. depolarising noise of probability p on every qubit.

The seed draws the kick-angle disorder, so a seed is a different circuit. With θz = 0 the model is
free-fermionic (integrable); θz > 0 breaks integrability (ablation). The non-Clifford strength is θx.
Observable: Z on the central qubit, tracked for cycles 1..10.

## Common representation

Every method works in the Pauli basis (local index I, X, Y, Z). A unitary or channel is a real Pauli transfer
matrix (PTM) built numerically from the matrices, so all methods share identical local maps. The
Heisenberg picture evolves the observable coefficients with the transposed one-cycle map; the Schroedinger
picture evolves the Pauli expectation vector of the state; <O(t)> is the overlap with the other side.
Because the cycle repeats, one run yields the whole time series (t = 1..T).

## Compared representations

Abbreviations: matrix product operator (MPO), matrix product density operator (MPDO), matrix product state (MPS), graphics processing unit (GPU), central processing unit (CPU).

| Name | Picture | What is stored | Truncation | Memory unit |
|---|---|---|---|---|
| Pauli Top-K (proposed focus) | Heisenberg | Pauli strings (packed key + coefficient) | keep K largest \|coefficient\| after every gate | 2 words per string |
| Heisenberg MPO (baseline) | Heisenberg | matrix product operator, local dimension 4 | bond dimension χ by singular value decomposition (SVD) in a canonical sweep | tensor entries |
| Schroedinger MPDO (standard noisy-circuit baseline, Cheng et al.) | Schroedinger | matrix product density operator, local dimension 4 | bond dimension χ, same sweep | tensor entries |
| Pauli weight cut (ablation) | Heisenberg | Pauli strings | drop strings above weight w | 2 words per string |

Memory is the **peak** number of stored words over the run, taken after truncation, so a method is charged for
what it must hold, not for its nominal parameter. Transient working buffers (the contracted two-site tensor of a bond update; the up-to-4K strings before truncation) are not counted for either family; both are a small constant factor of the stored size. Wall-clock times are logged but are not the comparison axis
(the Pauli code runs on the GPU, the matrix product code on the CPU).

## Reference solution

* n ≤ 12: dense Pauli-vector evolution (4^n real coefficients) in float64. Validated against an independent
  density-matrix simulator built from Kraus operators (agreement ~1e-15, unit tests).
* n > 12 at depth ≤ 6: the observable's light cone grows by one site per cycle, so the exact value equals the
  dense result on a window of 2·depth + 1 sites.

## Metrics

* Error of a run at depth T: maximum over cycles 1..T of |<Z_c(t)>_approx − <Z_c(t)>_exact|.
* **M*(ε, T)**: smallest memory whose error is ≤ ε and stays ≤ ε for all larger memories on the grid.
  Targets ε ∈ {0.032, 0.01, 0.0032} = 1/√S for S = 10³, 10⁴, 10⁵ shots; primary ε = 0.01, T = 10.
  A grid that never reaches ε gives a censored value, set to 4×10⁶ words in all log-ratio maps (a lower
  bound on the true memory). Values below 256 words (the smallest Pauli Top-K grid point, K = 128) are raised
  to 256 for every method, so a tie at the grid floor is not read as an advantage.
* Cells whose exact signal never exceeds ε are *trivial* and masked.
* Phase map value: mean over seeds of log10(M*(matrix product)/M*(Pauli Top-K)); positive means Pauli wins.
* Certification indicator: accumulated discarded squared-norm fraction (needs no reference). H3 is scored by
  whether, at equal memory, the representation with the smaller indicator also has the smaller true error.

## Quantum baseline

A noisy device is emulated at the level of its measurement statistics. For the observable ±1 with exact noisy
mean e(λ) at error rate λp, S shots per noise level give shot noise sqrt((1 − e²)/S). Zero-noise extrapolation
(ZNE, noise-scale factors λ = 1, 1.5, 2, Richardson weights) estimates the ideal value; its bias and shot noise
are computed in closed form from exact noisy trajectories (checked against Monte Carlo in the tests). Two
comparisons: (a) memory needed for a classical method to match the *noisy* device within its S-shot
resolution; (b) ZNE error against classical simulation of the *ideal* circuit at fixed memory.

## Experiments

| Stage | Setting | Chunks |
|---|---|---|
| main | n = 12, θx ∈ {0.15, 0.3, 0.5, 0.75, 1.0}, p ∈ {0, 0.005, 0.01, 0.02, 0.04, 0.08}, depth 10, 5 seeds | 150 |
| scale | n ∈ {8, 12, 16, 24}, θx ∈ {0.5, 1}, p = 0.02, depth 6, 5 seeds | 40 |
| noisetype (noise sweep) | depolarising / dephasing / amplitude damping, p = 0.02 | 15 |
| tilt (ablation) | θz ∈ {0, 0.3, 0.6} | 15 |
| weight (ablation) | weight cutoff w = 2..6 against Top-K | 20 |
| zne | exact noisy trajectories at λ = 1.5, 2 for the first 3 seeds of every main cell with p > 0 (75 files) | 1 file per cell |

Memory grids: χ ∈ {2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128}; K ∈ {2^7 ... 2^19}. A sweep stops once the
error is below 1e-4 (larger memory only improves it).
Noise sweep: p is varied over 6 values in the main grid, plus three channel types.
Ablations: Top-K versus weight cutoff; integrable versus non-integrable circuits; Schroedinger versus
Heisenberg storage.

## Compute and why it is enough

All experiments run on one laptop (RTX 5050 GPU limited to 60 % of memory, 6 CPU threads, `torch.set_num_threads(6)`).
The 240 chunks took 4.55 hours of summed chunk time (150 main chunks 3.02 hours; 10 to 208 s per chunk) plus 75 exact noise-scaling runs for the ZNE baseline, executed in resumable background sessions (finished chunks are skipped on rerun). Five seeds give error bars on a quantity that is a log-ratio of memories; the memory grid spans four
decades, which is wider than the largest effect found. 12 qubits keeps an exact reference for every cell; the
cost of scaling to larger chains is probed by the light-cone-exact `scale` stage, not by extrapolation.
