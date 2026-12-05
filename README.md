# streaming-regev-rns

> **Experimental Streaming Regev-RNS factoring pipeline with small-instance IBM QPU validation and exploratory RSA-2048 resource estimates.**

Research prototype of a **Streaming Regev + Residue Number System (RNS)** factoring pipeline compiled strictly to explicit **Clifford + Toffoli** gates (`{h, s, sdg, t, tdg, x, z, cx, ccx, reset, measure}` — zero `UnitaryGate` / `Operator` matrices), paired with **RANSAC + LLL/BKZ** dual-lattice filtering and parameterized **RSA-2048 FTQC** sensitivity bounds.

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

3. **Part 3 — RSA-2048 Surface-Code Parameterized Estimate (`rsa2048_ftqc_benchmark.py`)**
   * Parameterized lower-bound model under standard surface-code assumptions ($p_{\text{phys}} = 10^{-3}$, $t_{\text{cycle}} = 1.0\,\mu\text{s}$, $d = 23$, $d_{\text{Regev}} = 46$, $B = 12$, $63$ runs) with fixed component assumptions (`220` active logical @ `1,058`, `1,024` yoked memory @ `520`, `1` cultivation factory @ `140k`).
   * Distinguishes `128 × 17`-bit nominal channels (`M = 2,175` bits $> N$, requiring an unimplemented dual-base modular reduction proof) from single-base **`256 × 17`-bit** ($M = 4,348 > N^2 \approx 4,096$, `2×` Toffolis) and shows `+20%` routing raises physical qubits from `905,240` (conditional `0%` routing baseline) to **`1,086,288 > 1M`**.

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

### Part 3 — RSA-2048 Fault-Tolerant Resource Estimate (Conditional Baseline vs Literature)

| Architecture | Year | Logical Qubits | Physical Qubits | Toffoli Count | Runtime | Qubit-Days |
|---|---:|---:|---:|---:|---:|---:|
| **Streaming RNS-Regev (0% Route Baseline, `128`-RNS Nominal)** | 2026 | 1,244 ($0.61n$) | **905,240** (`0%` route; **`1,086,288`** @ `+20%`) | $1.03 \times 10^{10}$ (`2.06e10` single-base `256`-RNS) | 65.8 h (`131.5 h` @ `256`-RNS) | 2,480,020 |
| Gidney (`arXiv:2505.15917`) | 2025 | 1,400 | 900,000 (`< 1M`) | $5.10 \times 10^{9}$ | 120.0 h | 4,500,000 |
| Van Kirk & Gidney (`arXiv:2610.06733`) | 2026 | 8,644 | 20,000,000 | $8.00 \times 10^{9}$ | 40.0 h | 33,333,333 |
| Chevignard, Fouque & Schrottenloher (`ePrint 2024/222`, per run) | 2024 | 1,730 | 62,000,000 | $6.87 \times 10^{10}$ | 120.0 h | 310,000,000 |
| Gidney & Ekerå | 2021 | 6,189 | 20,000,000 | $2.62 \times 10^{9}$ | 8.0 h | 6,666,667 |

> **Scope & Model Note:** `905,240` physical qubits is a **parameterized, zero-routing conditional baseline** computed from fixed heuristic assumptions (`220` active logical, `1,024` yoked memory @ `520` phys/log, `1` cultivation factory @ `140,000` phys), not an end-to-end validation of physical routing, syndrome decoder bandwidth, factory stalling, or full-circuit failure budget. With `+20%` routing overhead (`1,086,288`), multiple factories, or single-base `256`-prime $M > N^2$ arithmetic (`2.06e10` Toffolis / `131.5h`), requirements exceed this lower bound.

### Part 4 — Live IBM Quantum QPU Validation (`ibm_marrakesh`, 156 Qubits)

Executed batched `SamplerV2` circuits (explicit Clifford+Toffoli + dynamic mid-circuit `reset`/`if_else`, `1,024` shots each) on **`ibm_marrakesh`** (**Job ID:** `dc9dg2co36ts73d2es90`, zero credentials stored in repo):

| Experiment | Backend ISA Metrics | Raw QPU Hardware Output (`1,024` shots) | Outcome |
|---|---|---|---|
| **2D Streaming Regev IQPE ($N=15$)** | 5 qubits, `56 cz`, depth `226`, 6 dynamic `reset` + `if_else` | `000000`: 537 (`(0.000, 0.000)`), `000100`: 449 (`(0.500, 0.000)`), 14 noise bins: 38 | **96.3% exact phase signal**; `RANSAC+BKZ` recovers **`3 × 5 = 15`** |
| **Bell Calibration Anchor** | 2 qubits, `1 cz`, depth `7` | `00`: 520, `11`: 491, errors: 13 | **`98.7%` Z-basis Bell correlation** (`P(00)+P(11)`) |
| **RNS `mod 3` Period Kernel** | 3 qubits, `59 cz`, depth `208` | `00`: 428, `01`: 301, `11`: 222, `10`: 73 | NISQ latency/noise phase shift (`mod3_match: false`) |
| **Full Barenco V-chain ($N=15$, ISA compile only)** | **`44,042 cz`**, depth **`107,059`** | Not submitted (ISA audit only) | Quantifies why full Barenco arithmetic needs FTQC |

#### Scaled Hardware Sweep (`ibm_marrakesh`, Job ID `dc9vgoko36ts73d3bd2g`, `512` shots, [`part7_ibm_scaled_qpu_report.json`](part7_ibm_scaled_qpu_report.json) & [`part7_d46_audit_evidence.json`](part7_d46_audit_evidence.json))

Using explicit 1-Toffoli Fredkin decomposition (`cx; ccx; cx` in [`ibm_scaled_validation.py`](ibm_scaled_validation.py)), all 7 circuits (including `d=16` and `d=46`) pass 100% noiseless dynamic `Statevector` + explicit `fpylll` (`method="proved"`, `float_type="mpfr"`, `precision=150`) verification (`--sim-only`, `unique=4`, `parity=1.0`, `[3, 5]` recovered for `d=8, 16, 46`) before QPU submission (`13.52s` live wall time, `3s` charged QPU time):

| Circuit | ISA Metrics (`ibm_marrakesh`) | Live QPU Measurement Result | Honest Scientific Interpretation |
|---|---|---|---|
| **Bell Calibration Anchor** | `2q`, `1 cz`, depth `7` | **`98.24%` Z-basis `P(00)+P(11)`** (`503/512`) | Z-basis readout/entangling check (not full Bell tomography) |
| **$N=21$ ($d=2$) Streaming IQPE** | `6q`, `10 cz`, `3` resets, depth `39` | **`98.05%`** valid signal (`502/512`; `262` on `0010`) | Phase peak for preselected $a=8$ + classical `gcd(8-1, 21)` → `[3, 7]` |
| **4-Ch Parallel RNS (`3,5,7,11`)** | `16q`, `29 cz`, `4` resets, depth `35` | **`99.02%` joint $U^2=I$ invariance** (`507/512`) | Identity branch (`99.8/99.4/99.8/100%`) + `U^1` marginals `0.482–0.500` (needs separate $U^1$ output check) |
| **Streaming Regev $d=4$ ($N=15$)** | `5q`, `56 cz`, `3` resets, depth `165` | **`72.46%`** parity (`371/512` vs `50%` rand) | Partial signal across all `16` bins; `fpylll`: `False` |
| **Streaming Regev $d=8$ ($N=15$)** | `5q`, `102 cz`, `7` resets, depth `287` | **`45.51%`** joint parity (`233/512`); **`74.80%`** (`383/512`) orthogonal to `r` | **`fpylll` recovers `r=[0,0,1,0,0,1,0,0]` (`11²≡1 mod 15`) → `[3, 5]`** from periodic `[4,14,11]` construction + QPU correlations |
| **Streaming Regev $d=16$ ($N=15$)** | `5q`, `198 cz`, `15` resets, depth `603` | **`8.79%`** joint parity (`45/512` vs `3.125%` rand) | Weak multi-dim signal; `fpylll` (incl. 12 RANSAC draws over 512 shots): `False` |
| **Streaming Regev $d=46$ ($N=15$)** | `5q`, `560 cz`, `45` resets, depth `1607` | **`0/512`** all-15 joint parity; **`53.91%–72.66%`** individual triples (`512/512` unique) | Genuine `46`-dim run; $P(\text{all 15}) \approx 0.000338$ predicts `~0.17` shots in 512 — insufficient joint signal for `fpylll` recovery (`False`) |

#### Follow-Up Out-of-Sample & Distinct-Generator Validation (`ibm_marrakesh`, Job ID `dca2cno6hquc73a6r8b0`, `4,096` shots/circuit, [`ibm_followup_validation.py`](ibm_followup_validation.py) & [`part8_ibm_followup_report.json`](part8_ibm_followup_report.json))

Directly addresses held-out evaluation, distinct non-repeating generators, `ZZ+XX` Bell witness, and genuine controlled-$U^2 \neq I$ RNS execution via strict chronological split (`[0:2048)` train vs untouched `[2048:4096)` held-out, `8s` charged QPU time):

| Circuit | ISA Metrics (`ibm_marrakesh`) | Discovery Split `[0:2048)` | Held-Out Split `[2048:4096)` / Contrast Check |
|---|---|---|---|
| **Bell `ZZ` & `XX` Witnesses** | `2q`, `1 cz`, depth `7` each | `⟨ZZ⟩ = 0.9756 ± 0.0067`, `⟨XX⟩ = 0.9624 ± 0.0083` | **2-stabilizer witness `F(|Φ⁺⟩) ≥ 0.9690 ± 0.0053` (`95%` CI `[0.9636, 0.9743]`, not full tomography)** |
| **Distinct-Generator `d=4` (`[2, 4, 11, 13]`, $B=[2,1,1,2]$)** | `5q`, `196 cz`, `5` resets, `2` `if_else`, depth `547` | **`fpylll` recovers `r=[0,-1,0,-2]`** (`4⁻¹·13⁻² ≡ 1 mod 15`) → **`[3, 5]`** | **`1,410 / 2,048 = 68.85%` orthogonal** (`Z = +17.06` vs `50%` rand, chronological split within same job) |
| **Streaming Regev `d=8` Held-Out (`[4,14,11,...]`)** | `5q`, `102 cz`, `7` resets, depth `288` | **`fpylll` recovers `r=[-1,-1,1,0,0,0,0,0]`** (`4⁻¹·14⁻¹·11 ≡ 1 mod 15`) → **`[3, 5]`** | **`1,689 / 2,048 = 82.47%` orthogonal** (`Z = +29.39`); joint 2-triple parity `51.22%` (`vs 25%`) |
| **3-Ch True $U^2 / U^1$ RNS (`mod 3, 5, 7`, ZERO `H;H` skip)** | `12q`, `180 cz`, `3` resets, `3` `if_else`, depth `340` | Real $U^2$ & $U^1$ + `S†` feedback across `4,096` shots (classical overlap `0.9902` train/ho) | **`mod 3`: `92.1%`** $U^2=I$; **`mod 5`**: `0.9992` classical overlap; **`mod 7`**: washed to uniform `[1013,1051,1013,1019]` vs ideal `[198,126,61,127]` (Bhattacharyya is distribution overlap, not quantum fidelity) |

*(Backend error diagnostics on `ibm_marrakesh`: median `cz` error `0.00256`, median readout error `0.01587`, median `T1 = 168.43 μs`, median `T2 = 84.79 μs` — explaining both multi-channel `mod 7` contrast washout at `depth 340` and `d=46` unencoded decay over `45` sequential mid-circuit resets.)*

#### Independent Second-Job Cross-Validation (`ibm_marrakesh`, Job ID `dca4afso36ts73d3i7ug`, `4,096` shots, `3s` QPU time, [`part9_ibm_independent_d4_report.json`](part9_ibm_independent_d4_report.json))

* **Cross-Job Confirmation of Pre-Registered Distinct Relation `r = [0, -1, 0, -2]`:** Across `4,096` brand-new shots from a completely separate IBM job (`175 cz`, depth `528`), `r = [0, -1, 0, -2]` (discovered earlier in Job `dca2cno6hquc73a6r8b0`) achieved **`2,653 / 4,096 = 64.77%` orthogonality (`Z = +18.91`)** (`65.38%` in `[0:2048)` and `64.16%` in `[2048:4096)`).
* **Honest Blind Rediscovery Variance:** Single-window `fpylll` discovery on Job 2's `[0:2048)` split yielded separate unit/axis candidates (`[]` non-trivial), showing cross-job stability of the already-discovered relation alongside NISQ run-to-run sensitivity during fresh unseeded discovery.

### Part 5 — Pure Rust (`std`-only) Acceleration & 3-Gap Research Audit ([`rust_regev/`](rust_regev/Cargo.toml))

Implemented zero-dependency pure Rust (`edition = 2021`) verification suite built via **Callidus CLI (`--model gpt-6-astra`)**:

| Module / Audit | Scope & Method | Verified Rust Result |
|---|---|---|
| **Clifford+Toffoli Simulator** (`simulator.rs`) | Cuccaro ripple-carry + reversible `ctrl_mod_mul` across $N \in \{15, 21, 35, 77, 143\}$ | **`90.35 ms`** full 5-semiprime sweep; **`20/20` unit tests PASS** (`40.89s` with proved MPFR `cargo test`, `0` compiler warnings) |
| **`17`-bit RNS Quantum Channel** (`simulator.rs`) | `57`-qubit Clifford+Toffoli `ctrl_mod_mul` compiled over real `17`-bit RNS primes ($65537, 65543, 131071$) | **`252 / 252` (`100%`)** exact unitary + `0` dirty ancillas (`6,205` CCX, `21,172` total gates @ $p=65537$) |
| **$d=2$ Real-GCD Solver** (`lattice.rs`) | Dual-lattice embedding + `RANSAC+LLL` / `RANSAC+BKZ` | **`20 / 20` (`100%`)** recovery (`Naive LLL` fails `7/20`) |
| **RSA-2048 $M > N^2$ RNS Proof & Audit** (`rns_audit.rs`) | `BigUint` (`80` limbs = `5,120`-bit): `128 × 17`-bit (`M = 2,175` bits) vs `256 × 17`-bit (`M = 4,348` bits $> N^2 > 4,096$) + guard prime ($k_{\text{exact}} \in [0, 255] \ll p_{\text{guard}}$) + `25` adversarial/random `2048`-bit mod-mul vectors | `128`-prime overflows `N^2`: **`100/100`** errors vs **`256`-prime guarded CRT: `0/100`** + **`0/25`** adversarial mod-mul errors + corner `M-1` PASS |
| **FTQC Factory/Routing Audit** (`ftqc_audit.rs`) | `72`-row sensitivity over $B \in \{12, 22, 24\}$, `1..8` factories, `+0..35%` routing + single-base `256`-RNS & validated `6,205`-CCX compiled arithmetic recalculation | **Conditional zero-routing baseline** ($B=12$): `905,240` phys (`65.75h`) $\to +20\%$ route: `1,086,288` (`> 1M`); single-base `256`-RNS = `20.58B` Toffolis; **recalculated @ compiled `6,205` CCX/ch (`2.684×` vs `2,312`):** `27.62B` (`176.4h` 128-RNS) / `55.24B` (`352.9h` 256-RNS) |
| **$d=46$ Pure-Rust Bounded LLL** (`lattice.rs`) | Planted synthetic $d=46$ ($D \approx 98$) with overflow-safe `106-bit` `Dd::from_i128` + full `Dd` GSO (`25k`-iter cap) | Eliminates `f64` truncation cleanly (`test_dd_from_i128_preserves_106_bits` PASS); `25k`-step LLL alone stops early (`false`), motivating real GMP/MPFR BKZ below |
| **$d=46$ Genuine GMP/MPFR BKZ Solver** (`d46_fpylll_solver.py`, `lattice.rs`) | **`fpylll 0.6.4`** (GMP `mpz` + explicit `method="proved", float_type="mpfr", precision=150` GSO + `LLL`/`BKZ-2.0`), **blind non-oracle consensus**, strict **`cargo test`** assertions | **Zero-noise `6/6` PASS** (seeds `777, 1001, 2026`, `B=12, 22, 24`, + **dense `norm2=46` `BKZ-20`**, `5.23s–17.19s`); **Noisy `k=16` RANSAC `3/3` PASS**: `5%` (`1.13s`), `10%` (`11.91s`), `20%` (`145.96s`, `102/128` inliers) |

---

## Reproducing Locally

**One-Command Offline Verification (Zero IBM API keys required — see [`REPRODUCE.md`](REPRODUCE.md)):**

```bash
pip install -r requirements.txt
./reproduce_all.sh          # Ideal sims + zero-trust raw QPU replay & fpylll + 20/20 Rust tests
# Or replay raw archived QPU bitstrings directly:
python3 verify_reproducibility.py
```

Individual benchmark commands:
```bash
python3 step1_validate_fix.py
python3 regev_streaming_engine.py --shots 12 --noise
python3 regev_lattice_solver.py
python3 d46_fpylll_solver.py
python3 rns_independent_crosscheck.py   # 122/122 Python arbitrary-precision int vs Rust CRT checks
python3 rsa2048_ftqc_benchmark.py
# Optional live IBM QPU runs (require IBM_QUANTUM_API_KEY & IBM_QUANTUM_CRN env vars):
python3 ibm_hardware_validation.py
python3 ibm_scaled_validation.py --shots 512 --backend ibm_marrakesh
python3 ibm_followup_validation.py --shots 4096 --backend ibm_marrakesh
python3 ibm_followup_validation.py --independent-d4-only --shots 4096 --backend ibm_marrakesh

# Rust verification suite (20 tests, enforcing strict fpylll d=46 recovery) & gap-closure benchmark:
cd rust_regev && cargo test && cargo build --release && ./target/release/streaming_regev_rs
```

### Explicit Limitations & Scope
* **RSA-2048 FTQC (`905,240` physical qubits):** Exploratory, parameterized zero-routing lower bound (`+20%` routing = `1,086,288 > 1M`); physical 2D routing, syndrome decoder bandwidth, and factory buffer stalls are not yet unified into a full placed-and-routed surface-code compilation. Reconciling `SensitivityRow` in `ftqc_audit.rs` directly with the validated compiled Cuccaro-Barenco arithmetic (`6,205` CCX/ch vs `2,312` analytical = `2.684×`) raises the 1-factory nominal baseline from `65.75h` (`128`-RNS analytical) to **`176.5h` (`128`-RNS compiled)** and **`352.9h` (`256`-RNS compiled, $M > N^2$)**.
* **High-Dimensional Lattice ($d=46$):** Solved & asserted (`6/6` zero-noise, `3/3` noisy `5%..20%`) via `fpylll` (GMP `mpz` + explicit `method="proved", float_type="mpfr", precision=150` GSO + `LLL`/`BKZ-2.0`) on synthetic planted instances (`d46_frozen_instances.json`). On live `ibm_marrakesh` QPU hardware (`part7_d46_audit_evidence.json`), `d=8` recovers `[0,0,1,0,0,1,0,0]` → `[3, 5]` (`74.80%` orthogonal shots), while unencoded `d=16` (`8.79%`) and `d=46` (`0/512` across both `15` 3-tuples = `45` coords and full `46`-coord periodic check; seeded `13`-trial RANSAC `fpylll` returns `False`) did not retain enough simultaneous joint signal for recovery.
* **Part 8 & Part 9 Held-Out, Distinct-Generator & RNS Scope ([`part8_ibm_followup_report.json`](part8_ibm_followup_report.json), [`part9_ibm_independent_d4_report.json`](part9_ibm_independent_d4_report.json)):** Part 8 validates chronological halves (`[0:2048)` train vs `[2048:4096)` held-out within job `dca2cno6hquc73a6r8b0`) for distinct-generator `d=4` (`[2,4,11,13]`, `68.85%`, `Z=+17.06`), `d=8` (`82.47%`, `Z=+29.39`), 2-basis Bell witness `F ≥ 0.9690 ± 0.0053` (`95%` CI, not full 3-basis tomography), and 3-channel RNS (`mod 3` `92.1%`, while `mod 7` washed out to uniform `[1013, 1051, 1013, 1019]` vs ideal `[198, 126, 61, 127]` — classical Bhattacharyya overlap `0.9806` must not be interpreted as quantum fidelity). Part 9 validates Job 1's `[0,-1,0,-2]` across a **separate independent QPU job (`dca4afso36ts73d3i7ug`, `4,096` shots: `64.77%`, `Z=+18.91`)**, though fresh single-window `fpylll` discovery on Job 2 alone returned `[]`. RSA-scale hardware arithmetic & factorization are not demonstrated.
* **Archived Reproduction Log:** Full `./reproduce_all.sh` terminal run preserved in [`reproduce_all_output.log`](reproduce_all_output.log).

Full detailed findings and JSON reports: [`BOSS_CHALLENGE_REPORT.md`](BOSS_CHALLENGE_REPORT.md), [`part1_circuit_report.json`](part1_circuit_report.json), [`part2_noise_recovery_report.json`](part2_noise_recovery_report.json), [`part3_rsa2048_showdown.json`](part3_rsa2048_showdown.json), [`part4_ibm_hardware_report.json`](part4_ibm_hardware_report.json), [`part5_rust_gap_closure_report.json`](part5_rust_gap_closure_report.json), [`part6_d46_fpylll_report.json`](part6_d46_fpylll_report.json), [`part7_ibm_scaled_qpu_report.json`](part7_ibm_scaled_qpu_report.json), [`part7_d46_audit_evidence.json`](part7_d46_audit_evidence.json), [`part8_ibm_followup_report.json`](part8_ibm_followup_report.json), and [`part9_ibm_independent_d4_report.json`](part9_ibm_independent_d4_report.json).

