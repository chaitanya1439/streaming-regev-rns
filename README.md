# streaming-regev-rns

Space-optimized, noise-robust **2D Streaming Regev + Approximate Residue Arithmetic (RNS)** factoring pipeline compiled strictly to explicit **Clifford + Toffoli** gates (`{h, s, sdg, t, tdg, x, z, cx, ccx, reset, measure}` — zero `UnitaryGate` / `Operator` matrices), paired with **RANSAC + LLL/BKZ** dual-lattice outlier filtering and an **RSA-2048 Fault-Tolerant Surface-Code** spacetime analysis.

Implemented, debugged, and verified end-to-end using **Callidus CLI (`--privacy` mode)**.

![Callidus CLI Execution and Verification](callidus_real_terminal.png)

---

## Architecture Highlights

1. **Part 1 — Clifford+Toffoli Streaming IQPE Engine (`regev_streaming_engine.py`, `toffoli_arith.py`, `clifford_toffoli_rns.py`)**
   * Explicit LSB-first Barenco V-chain `mcx_ccx`, `ctrl_add_const`, `ctrl_cmp_lt_const`, `ctrl_add_mod_n`, and `ctrl_mod_mul` compiled strictly to `{h, s, sdg, t, tdg, x, z, cx, ccx, reset, measure}`.
   * Single coherent target register `y_reg` shared across all $d = 2$ Regev dimensions with a recycled control qubit via Kitaev MSB → LSB Iterative QPE and semi-classical `{sdg, tdg}` feedback.
   * Exact `SparseStatevector` (`Dict[int, complex]` with zero-free permutations and clean measurement-conditional-`X` reset), verified to match Qiskit `Statevector.from_instruction` across 20 random Clifford+T+CCX circuits (`max_diff < 1e-12`).

2. **Part 2 — Noise-Robust Dual-Lattice Solver (`regev_lattice_solver.py`)**
   * Constructs the integer $(d + m) \times (d + m)$ dual-lattice embedding from actual `StatevectorTrajectorySimulator` phase samples.
   * Combines **RANSAC consensus** + **Huber outlier loss** with from-scratch **LLL** ($\delta = 0.99$) and **BKZ** ($\beta = 4$), rejecting trivial multiples and recovering exact $(p, q)$ across all 5 semiprimes $N \in \{15, 21, 35, 77, 143\}$ under $0\%, 15\%, 20\%$, and $25\%$ shot corruption (**20/20 = 100%** recovery vs **10/20** failures for Naive LLL).

3. **Part 3 — RSA-2048 Surface-Code Spacetime Showdown (`rsa2048_ftqc_benchmark.py`)**
   * Evaluated under standard surface-code assumptions ($p_{\text{phys}} = 10^{-3}$, $t_{\text{cycle}} = 1.0\,\mu\text{s}$, $d = 23$, $128$ 17-bit RNS moduli, $d_{\text{Regev}} = 46$, $B = 12$, $63$ runs).

---

## Verified Benchmark Results

### Part 1 — 2D Clifford+Toffoli Circuit Scaling

| $N$ | Qubits | Total Gates | `CCX` Count | Depth | `UnitaryGate` Check | Good Phase Samples |
|---:|---:|---:|---:|---:|---|---:|
| 15 | 18 | 4,945 | 3,528 | 3,864 | `PASS` (0) | 2 / 2 (`100.0%`) |
| 21 | 20 | 10,894 | 8,811 | 9,104 | `PASS` (0) | 3 / 7 (`42.86%`) |
| 35 | 22 | 20,657 | 17,756 | 18,165 | `PASS` (0) | 4 / 9 (`44.44%`) |
| 77 | 25 | 34,538 | 30,876 | 30,858 | `PASS` (0) | 4 / 11 (`36.36%`) |
| 143 | 28 | 55,244 | 50,530 | 50,613 | `PASS` (0) | 9 / 10 (`90.00%`) |

### Part 2 — Factor Recovery Under Shot Corruption (`0% – 25%`)

| Method | $N = 15$ | $N = 21$ | $N = 35$ | $N = 77$ | $N = 143$ | Overall |
|---|---|---|---|---|---|---:|
| Naive Full-Lattice LLL | ✅ / ✅ / ✅ / ✅ | ❌ / ✅ / ✅ / ✅ | ✅ / ❌ / ❌ / ✅ | ❌ / ❌ / ❌ / ✅ | ❌ / ❌ / ❌ / ❌ | 10 / 20 (`50%`) |
| **RANSAC + LLL** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **20 / 20 (`100%`)** |
| **RANSAC + BKZ** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **✅ / ✅ / ✅ / ✅** | **20 / 20 (`100%`)** |

### Part 3 — RSA-2048 Fault-Tolerant Resource Comparison

| Architecture | Year | Logical Qubits | Physical Qubits | Toffoli Count | Runtime | Qubit-Days |
|---|---:|---:|---:|---:|---:|---:|
| **Streaming RNS-Regev + Yoked Memory (This Work)** | 2026 | **1,244** ($0.61n$) | **905,240** (`< 1M`) | $1.03 \times 10^{10}$ | **65.8 h** | **2,480,020** |
| Gidney (`arXiv:2505.15917`) | 2025 | 1,400 | 900,000 (`< 1M`) | $5.10 \times 10^{9}$ | 120.0 h | 4,500,000 |
| Van Kirk & Gidney (`arXiv:2610.06733`) | 2026 | 8,644 | 20,000,000 | $8.00 \times 10^{9}$ | 40.0 h | 33,333,333 |
| Chevignard, Fouque & Schrottenloher (`ePrint 2024/222`, per run) | 2024 | 1,730 | 62,000,000 | $6.87 \times 10^{10}$ | 120.0 h | 310,000,000 |
| Gidney & Ekerå | 2021 | 6,189 | 20,000,000 | $2.62 \times 10^{9}$ | 8.0 h | 6,666,667 |

---

## Reproducing Locally

```bash
pip install qiskit numpy scipy
python3 step1_validate_fix.py
python3 regev_streaming_engine.py --shots 12 --noise
python3 regev_lattice_solver.py
python3 rsa2048_ftqc_benchmark.py
```

Full detailed findings and JSON reports: [`BOSS_CHALLENGE_REPORT.md`](BOSS_CHALLENGE_REPORT.md), [`part1_circuit_report.json`](part1_circuit_report.json), [`part2_noise_recovery_report.json`](part2_noise_recovery_report.json), and [`part3_rsa2048_showdown.json`](part3_rsa2048_showdown.json).
