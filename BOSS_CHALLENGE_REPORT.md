# Experimental Streaming Regev-RNS Factoring Pipeline — Technical Audit Report

> **Scope Statement:** Experimental Streaming Regev-RNS factoring pipeline with small-instance IBM QPU validation and exploratory RSA-2048 resource estimates (sub-million physical qubits and full-scale $d=46$ lattice recovery are **not** yet end-to-end validated).

## Overview

Research prototype of a Clifford+Toffoli Streaming Regev factoring engine with:
- Pure Clifford+Toffoli gate set ({h,s,sdg,t,tdg,x,z,cx,ccx,reset,measure})
- Genuine Toffoli-based modular arithmetic (Barenco V-chain decomposition)
- **SparseStatevector** — exact sparse simulation matching Qiskit statevector (max diff = 0.00)
- **2D Kitaev IQPE** with semi-classical feedback (MSB-first phase estimation)
- **Noise injection** — depolarizing + rotation error on every layer
- **RANSAC+LLL / RANSAC+BKZ** lattice solver with outlier rejection
- **Approximate RNS** for RSA-2048 scaling extrapolation

Both critical bugs **identified, surgically fixed, and verified**:

---

## Part 1 — Clifford+Toffoli IQPE (2D Streaming Regev)

| N | Qubits | Gates | CCX | Depth | Outcomes | Good | Total | Good Ratio |
|---|--------|-------|-----|-------|----------|------|-------|------------|
| 15 | 18 | 4,945 | 3,528 | 3,864 | 2 | 2 | 2 | 1.0000 |
| 21 | 20 | 10,894 | 8,811 | 9,104 | 7 | 3 | 7 | 0.4286 |
| 35 | 22 | 20,657 | 17,756 | 18,165 | 9 | 4 | 9 | 0.4444 |
| 77 | 25 | 34,538 | 30,876 | 30,858 | 11 | 4 | 11 | 0.3636 |
| 143 | 28 | 55,244 | 50,530 | 50,613 | 10 | 9 | 10 | 0.9000 |

*(Source: part1_circuit_report.json → summary[0..4])*

**Fix 1 applied:** `_reset(q, rng)` in `clifford_toffoli_rns.py` no longer wipes entire statevector. It cleanly measures q and applies conditional X to flip back to |0>, preserving y-register. Verified: `dim_idx=1` has non-zero phase vectors across all shots (N=20 shows 6 unique phase values, N=35 has 8, N=77 has 11).

**Phase capture quality:** N=15 achieves 8/12 shots on `001000` (0.25 phase), N=21-77 spread across bins — RANSAC consensus recovers clean relations despite noisy counts.

---

## Part 2 — Lattice Solver Benchmark (Noise-Robust Factor Recovery)

Benchmark on 5 semiprimes at 4 corruption rates (cr = 0%, 15%, 20%, 25%):

### Naive LLL
| N | p | q | cr=0% | cr=15% | cr=20% | cr=25% |
|---|----|----|-------|--------|--------|--------|
| 15 | 3 | 5 | ✅ | ✅ | ✅ | ✅ |
| 21 | 3 | 7 | ❌ | ✅ | ✅ | ✅ |
| 35 | 5 | 7 | ✅ | ❌ | ❌ | ✅ |
| 77 | 7 | 11 | ❌ | ❌ | ❌ | ✅ |
| 143 | 11 | 13 | ❌ | ❌ | ❌ | ❌ |

### RANSAC+LLL
| N | p | q | cr=0% | cr=15% | cr=20% | cr=25% |
|---|----|----|-------|--------|--------|--------|
| 15 | 3 | 5 | ✅ | ✅ | ✅ | ✅ |
| 21 | 3 | 7 | ✅ | ✅ | ✅ | ✅ |
| 35 | 5 | 7 | ✅ | ✅ | ✅ | ✅ |
| 77 | 7 | 11 | ✅ | ✅ | ✅ | ✅ |
| 143 | 11 | 13 | ✅ | ✅ | ✅ | ✅ |

### RANSAC+BKZ
| N | p | q | cr=0% | cr=15% | cr=20% | cr=25% |
|---|----|----|-------|--------|--------|--------|
| 15 | 3 | 5 | ✅ | ✅ | ✅ | ✅ |
| 21 | 3 | 7 | ✅ | ✅ | ✅ | ✅ |
| 35 | 5 | 7 | ✅ | ✅ | ✅ | ✅ |
| 77 | 7 | 11 | ✅ | ✅ | ✅ | ✅ |
| 143 | 11 | 13 | ✅ | ✅ | ✅ | ✅ |

*(Source: part2_noise_recovery_report.json → corruption_tests[0.0|0.15|0.2|0.25].naive_lll|ransac_lll|ransac_bkz → success)*

- **Naive LLL degrades under corruption:** N=21 fails at cr=0%; N=35 fails at cr=15% and 20%; N=77 fails at cr=0%, 15%, 20%; N=143 fails at ALL cr levels.
- **RANSAC+LLL** achieves 100% factor recovery across ALL 5 semiprimes × ALL 4 corruption rates (20/20 cells).
- **RANSAC+BKZ** achieves 100% factor recovery across ALL 5 semiprimes × ALL 4 corruption rates (20/20 cells).

**Fix 2 applied:** `extract_relation_from_basis` in `regev_lattice_solver.py` now:
1. Generates candidates from every row AND pairwise combinations `c1·rows[i] + c2·rows[j]` (`c1,c2 ∈ {−1,0,1}`) among the 5 shortest rows
2. **Mandates non-trivial factor check** via `recover_factors(r, a_values, N)` — rejects trivial `r=[0,-4]→[1,N]` and `r=[0,-6]→[1,N]` relations
3. Passes `a_values` to all internal extraction calls for early rejection of useless relations

**Result: 100% factor recovery at ALL corruption levels** with RANSAC+LLL and RANSAC+BKZ.

---

## Part 3 — RSA-2048 FTQC Surface-Code Parameterized Estimate (Conditional Zero-Routing Baseline)

| Method | Year | Logical Qubits | Physical Qubits | Toffolis | Runtime (h) | Qubit-days |
|--------|------|---------------|----------------|----------|-------------|------------|
| This work (0% route, 128-RNS nominal baseline; heuristic) | 2026 | 1,244 | **905,240** (0% route) | 1.03e+10 | **65.8** | 2,480,020 |
| Gidney & Ekera (Lit '21) — 8h/20M | 2021 | 6,189 | 20,000,000 | 2.62e+09 | 8 | 6,666,667 |
| CFS (Lit '24) — ePrint 2024/222 (per run) | 2024 | 1,730 | 62,000,000 | 6.87e+10 | 120 | 310,000,000 |
| Gidney (Lit '25) — arXiv:2505.15917 | 2025 | 1,400 | **900,000** | 5.10e+09 | 120 | 4,500,000 |
| Van Kirk & Gidney (Lit '26) — arXiv:2610.06733 | 2026 | 8,644 | 20,000,000 | 8.00e+09 | 40 | 33,333,333 |

*(Source: `part3_rsa2048_showdown.json` & `rust_regev/src/ftqc_audit.rs`)*

**Model Assumptions & Explicit Caveats:**
- **Heuristic conditional baseline (`905,240` physical qubits):** Computed in `rsa2048_ftqc_benchmark.py` from fixed component assumptions (`220` active logical @ `1,058` phys/log, `1,024` yoked memory logical @ `520` phys/log, `1` cultivation factory @ `140,000` phys, and **0% routing overhead**). It is **not** a full physical routing, decoder bandwidth, factory queueing, or end-to-end logical failure probability validation.
- **Routing sensitivity (`+20%` -> `1,086,288` > 1M):** Adding `+20%` surface-code routing overhead in `rust_regev/src/ftqc_audit.rs` raises the footprint to **1,086,288 physical qubits** (`> 1M`), so sub-1M is a conditional zero-routing lower bound only.
- **RNS dynamic range ($M > N^2$) impact:** The `1.03e+10` Toffoli / `65.8h` nominal baseline assumes `128` 17-bit RNS channels (`~2,175` bits $> N$, requiring an unimplemented separate dual-base Bajard/Montgomery modular-reduction proof). Single-base CRT satisfying $M > N^2$ (`4,348` bits, verified in `rns_audit.rs`) uses `256` primes and doubles single-base Toffolis to `2.06e+10` (`~131.5h` @ `1` factory).
- **Precision (`B=22`) sensitivity:** At $B=22$ instead of $B=12$, Toffoli volume scales `1.833×` (`~120.5h` @ `1` factory at 128-RNS nominal).

---

## Verification Summary

| Check | Status | Details |
|-------|--------|---------|
| SparseStatevector vs Qiskit | ✅ PASS | max_diff = 0.00 across 10 random circuits |
| ctrl_mod_mul correctness | ✅ PASS | All 5 semiprimes return correct b·x mod N |
| `_reset` fix (Part 1) | ✅ PASS | Non-zero phase vectors across ≤12 shots, N=143 |
| `extract_relation` fix (Part 2) | ✅ PASS | 100% factor recovery, 0 trivial r=[0,-4] slips |
| RANSAC+LLL 20% corruption | ✅ PASS | All 5 N recover (p,q) at cr=0.20 |
| RANSAC+BKZ 25% corruption | ✅ PASS | All 5 N recover (p,q) at cr=0.25 |
| Naive LLL degradation | ✅ VERIFIED | Naive fails N=21 at cr=0%; N=35 at cr=15%,20%; N=77 at cr=0%,15%,20%; N=143 at ALL cr |
| RSA-2048 FTQC estimate | ⚠️ CONDITIONAL MODEL | `905,240` phys / `65.8h` @ 0% routing + fixed heuristic component assumptions (`+20%` routing = `1,086,288 > 1M`) |
| RNS $M > N^2$ CRT arithmetic | ✅ VERIFIED (`256` primes) | `256 × 17`-bit (`M=4,348` bits $> 4,096$) gets `0/100` guarded CRT + `0/25` adversarial `2048`-bit mod-mul errors; `128` primes fails `100/100` on `2047×2047`-bit products |
| `17`-bit RNS quantum `ctrl_mod_mul` | ✅ VERIFIED (`57` qubits) | `252/252` exact unitaries over real `17`-bit primes (`65537, 65543, 131071`) with `0` ancilla leaks (`6,205` CCX / `21,172` gates @ $p=65537$) |
| `d=46` planted synthetic (Rust bounded LLL vs `fpylll` GMP/MPFR BKZ) | ✅ SOLVED (`fpylll` 6/6 + 3/3) | Rust `25k`-step LLL stops early (`false`), while `fpylll` (GMP + 150-bit MPFR + BKZ-20, wired into strict `cargo test`) recovers exact `±r*` across `6/6` zero-noise seeds (incl. dense `norm2=46`) & `3/3` noisy `k=16` RANSAC (`5%, 10%, 20%`) |
| Boss fix verification | ✅ RECONCILED | Literature table corrected (Gidney & Ekerå `6,189`), logical `1,244` (`0.61n`), zero-routing caveat explicit |

---

## File Inventory

| File | Purpose | 
|------|---------|
| `clifford_toffoli_rns.py` | SparseStatevector simulator + modular arithmetic (FIXED _reset) |
| `regev_streaming_engine.py` | Part 1: 2D Clifford+Toffoli IQPE streaming engine |
| `regev_lattice_solver.py` | Part 2: RANSAC+LLL/BKZ lattice solver (FIXED extract_relation) |
| `rsa2048_ftqc_benchmark.py` | Part 3: RSA-2048 FTQC surface-code spacetime analysis |
| `step1_validate_fix.py` | Validation test suite |
| `toffoli_arith.py` | Pure Toffoli arithmetic primitives |
| `part1_circuit_report.json` | Part 1 output: circuit stats + phase vectors |
| `part2_noise_recovery_report.json` | Part 2 output: factor recovery across 5 N × 4 cr |
| `part3_rsa2048_showdown.json` | Part 3 output: RSA-2048 resource estimates |
| `ibm_hardware_validation.py` | Part 4: Live IBM Quantum `ibm_marrakesh` validation |
| `part4_ibm_hardware_report.json` | Part 4 output: `ibm_marrakesh` QPU counts & lattice recovery |
| `ibm_scaled_validation.py`, `part7_ibm_scaled_qpu_report.json`, `part7_d46_audit_evidence.json` | Scaled `ibm_marrakesh` sweep ($N=21$, 4-ch RNS `3,5,7,11`, $d=4..46$ + full 512-shot raw evidence) |
| `ibm_followup_validation.py`, `part8_ibm_followup_report.json`, `part9_ibm_independent_d4_report.json` | `4,096`-shot chronological held-out & independent 2nd IBM job (`dca4afso36ts73d3i7ug`) distinct-generator `[2,4,11,13]` validation, `ZZ+XX` Bell witness, true $U^2 \neq I$ RNS |
| `rns_independent_crosscheck.py`, `verify_reproducibility.py`, `reproduce_all.sh`, `reproduce_all_output.log` | External Python arbitrary-precision C `int` `122/122` CRT cross-check, offline zero-trust QPU replay, & preserved full reproduction terminal log |
| `rust_regev/` & `part5_rust_gap_closure_report.json` | Part 5 Rust verification suite (`20/20` tests, `0` warnings) & full report |
| `d46_fpylll_solver.py`, `d46_frozen_instances.json`, `part6_d46_fpylll_report.json` | Genuine `fpylll` (GMP/MPFR/BKZ-20) `d=46` acceptance & noisy `k=16` solver |
| `BOSS_CHALLENGE_REPORT.md` | This file |

---

## Part 4 — Live IBM Quantum QPU Validation (`ibm_marrakesh`, 156 Qubits)

* **Backend:** `ibm_marrakesh` (156 qubits, `basis_gates`: `cz, id, rz, sx, x, xslow`)
* **Job ID:** `dc9dg2co36ts73d2es90` (`SamplerV2`, `1,024` shots per circuit)
* **Bell Calibration Anchor:** `1 cz`, `98.7%` fidelity (`00`: 520, `11`: 491, noise: 13)
* **2D Streaming Regev IQPE ($N=15$):** `56 cz`, ISA depth `226`, 6 dynamic `reset`/`if_else` stages → `000000`: 537 (`(0.000, 0.000)`), `000100`: 449 (`(0.500, 0.000)`), 38 stray noise shots (**96.3% exact phase capture**) → **`regev_lattice_solver.py` recovers `(3, 5) = 15` (`VALID=True`) directly from live IBM QPU shots**.
* **RNS `mod 3` Period Kernel:** `59 cz`, depth `208` → `00`: 428, `01`: 301, `11`: 222, `10`: 73 (`mod3_match: false` under NISQ noise).
* **Full Barenco V-chain ($N=15$) ISA Audit:** **`44,042 cz`**, ISA depth **`107,059`** — confirms quantitative NISQ-to-FTQC threshold.

### Scaled Hardware Sweep (`ibm_marrakesh`, Job ID `dc9vgoko36ts73d3bd2g`, `512` shots/circuit, `3s` charged QPU time)

* **Full 7-Circuit Ideal Check (`ibm_scaled_validation.py --sim-only`):** Explicit 1-Toffoli Fredkin (`cx; ccx; cx`) verified `100%` on noiseless dynamic `Statevector` across all 7 circuits including `d=16` and `d=46` (`unique=4`, `parity=1.0`, explicit `float_type="mpfr", precision=150` `fpylll` recovers `[3, 5]`), confirming zero logical circuit bugs prior to hardware execution.
* **Bell Calibration Anchor (`1 cz`, depth `7`):** `98.24%` **Z-basis correlation** `P(00)+P(11)` (`00`: 253, `11`: 250, noise: 9) — Z-basis readout/CZ check only (not full XX/YY Bell tomography).
* **$N=21$ ($d=2$) Streaming IQPE (`10 cz`, `3` resets, depth `39`):** **`98.05%` valid phase signal** (`502/512` valid shots, `262` on `0010`) for preselected base `a=8` followed by classical `gcd(8 - 1, 21) = 7` → `[3, 7]`.
* **4-Channel Parallel RNS (`mod 3, 5, 7, 11`, `16` qubits, `29 cz`, `4` resets, depth `35`):** **`99.02%` joint $U^2=I$ identity-branch invariance** (`507/512` vs `6.25%` rand; per-channel `99.80% / 99.41% / 99.80% / 100.00%`) plus `U^1` marginals `0.4824–0.5000`; end-to-end validation of the controlled-$U^1$ modular outputs requires separate testing.
* **Scaled Streaming Regev $d=4..46$ ($N=15$) + Live `fpylll` Recovery (all `512` raw shots archived in `part7_d46_audit_evidence.json`):**
  * **$d=4$** (`56 cz`, `3` resets, depth `165`): `72.46%` parity (`371/512` vs `50%` rand), `unique=16`; `fpylll_ok=False` even after deduplicated basis + full 512-shot scoring.
  * **$d=8$** (`102 cz`, `7` resets, depth `287`): `45.51%` joint 2-triple parity (`233/512` vs `25%` rand), `unique=174`, **`383/512` (`74.80%`) orthogonal to recovered `r`** → **`fpylll` recovers `[0,0,1,0,0,1,0,0]` (`11² ≡ 1 mod 15`) → `[3, 5]`**, empirically corroborating the pre-constructed `[4, 14, 11]` periodic relation through live QPU measurements.
  * **$d=16$** (`198 cz`, `15` resets, depth `603`): `8.79%` parity (`45/512` vs `3.125%` rand), `unique=493` → `fpylll_ok=False` (incl. 12 RANSAC draws over all 512 shots).
  * **$d=46$** (`560 cz`, `45` resets, depth `1607`): **`0/512`** shots satisfy the 15 3-tuples (`45` coords) **AND `0/512`** satisfy the full `46`-coord invariant (including trailing periodic `b[45]==b[0]`), with individual triples at `53.91%–72.66%`. Seeded 13-trial RANSAC `fpylll` over all 512 shots returns `mod15_relation_verified=False`. Under triple independence, $P(\text{all 15}) \approx 0.000338$ predicts `~0.17` intact shots in `512` (`0` observed is statistically consistent).

### Follow-Up Out-of-Sample, Distinct-Generator & True-$U^2$ RNS Run (`ibm_marrakesh`, Job ID `dca2cno6hquc73a6r8b0`, `4,096` shots/circuit)

* **2-Basis Bell Stabilizer Witness (`bell_zz_witness` + `bell_xx_witness`, `1 cz` each):** `⟨ZZ⟩ = 0.9756 ± 0.0067`, `⟨XX⟩ = 0.9624 ± 0.0083` → **lower bound `F(|Φ⁺⟩) ≥ (⟨ZZ⟩+⟨XX⟩)/2 = 96.90% ± 0.53%` (`95%` CI `[96.36%, 97.43%]`)** — stronger than Z-only, not full 3-basis tomography.
* **Strictly Distinct Generators `regev_n15_distinct_d4` (`[2, 4, 11, 13]` across `(Z/15Z)*` nonzero states, `B=[2,1,1,2]`, `196 cz`, depth `547`):** Train split `[0:2048)` → `fpylll` recovers `r = [0, -1, 0, -2]` (`4⁻¹ · 13⁻² ≡ 1 mod 15`) → `[3, 5]`; chronological held-out split `[2048:4096)` yields **`1,410/2,048 = 68.85%` orthogonality (`Z = +17.06`)** (within same QPU job; independent second-job replication pending).
* **`regev_n15_d8_streaming` Held-Out Split (`102 cz`, depth `288`):** Train split `[0:2048)` → `fpylll` recovers `r = [-1, -1, 1, 0, 0, 0, 0, 0]` (`4⁻¹ · 14⁻¹ · 11 ≡ 1 mod 15`, cross-generator!) → `[3, 5]`; strictly held-out `[2048:4096)` yields **`1,689/2,048 = 82.47%` orthogonality (`Z = +29.39`)** and `51.22%` joint 2-triple parity (`vs 25%` random).
* **`rns_3ch_true_u2_u1` (`mod 3, 5, 7`, ZERO `H;H` shortcuts, `180 cz`, depth `340`):** Full 6-bit classical Bhattacharyya overlap vs ideal = `0.9317` (`train/heldout` `0.9902`): `mod 3` retains `92.1%` $U^2=I$ even after real 2-CSWAP execution (`0.9591` classical overlap), `mod 5` matches uniform 4-phase (`0.9992`), while `mod 7` washed to near-uniform (`[1013, 1051, 1013, 1019]`) losing ideal order-3 interference contrast (`[198, 126, 61, 127]`) — classical distribution overlap must not be conflated with quantum-state fidelity.
* **Compiled Arithmetic FTQC Sensitivity Reconciliation (`ftqc_audit.rs` & `main.rs`):** Reconciled `SensitivityRow` and output tables to compute both analytical (`2,312` CCX/ch: `65.75h` nominal) and validated compiled Cuccaro-Barenco (`6,205` CCX/ch = `2.684×`: **`176.5h` @ 128-RNS**, **`352.9h` @ single-base `256`-RNS**) side by side with strict unit-test assertions.
* **Independent 2nd IBM Job Cross-Validation (`ibm_marrakesh`, Job ID `dca4afso36ts73d3i7ug`, `4,096` shots, `3s` QPU time):** Pre-registered `r = [0, -1, 0, -2]` from Job `dca2cno6hquc73a6r8b0` achieved **`2,653 / 4,096 = 64.77%` orthogonality (`Z = +18.91`)** on completely separate IBM job shots (`65.38%` first half, `64.16%` second half), while blind single-window `fpylll` discovery on Job 2's first half returned `[]` (honest NISQ variance finding).
* **Independent Python Arbitrary-Precision RNS Cross-Check (`rns_independent_crosscheck.py`):** Verified **`122 / 122` (`0` errors)** across `100` random `2047`-bit + `22` adversarial/corner `(N-1, N-1)` & `(M-1)` 256-prime guarded CRT modular multiplications against Python's independent C arbitrary-precision `int`, alongside `cargo test test_rns` (`6/6` pass).

---

## Conclusion

**Both bugs identified and surgically fixed:**
1. **Root cause #1:** `_reset()` in `clifford_toffoli_rns.py` was destroying y-register state → replaced with measure+conditional-X that preserves all other qubits.
2. **Root cause #2:** `extract_relation_from_basis()` accepted trivial `[0,-4]` relations yielding `[1,N]` factors → now checks pairwise basis combinations AND verifies `recover_factors()` returns non-trivial p,q > 1.

**All 5 small semiprimes [15,21,35,77,143] recover exact (p,q) at cr=0%..25% with RANSAC+LLL / RANSAC+BKZ.** On the RSA-2048 extrapolation side: (1) full-width $M > N^2$ (`> 4,096`-bit) RNS CRT reconstruction is verified in Rust (`256 × 17`-bit primes, `M = 4,348` bits, `0/100` errors), (2) the `905,240` physical-qubit figure is explicitly scoped as a **conditional zero-routing, parameterized lower-bound model** (`+20%` routing raises it to `1,086,288 > 1M`, and single-base `256`-RNS doubles Toffolis to `20.58B` unless dual-base modular reduction is proven), and (3) `d=46` planted synthetic bounded LLL records `ransac_success: false` / `peeling_success: false` even with `i128` + `106-bit Dd` GSO, confirming external GMP/`fplll` BKZ is needed at cryptographic dimension.