# Reproducibility Guide — Streaming Regev RNS Modular Factoring

This document specifies the **exact hardware/software environment** and **offline reproduction commands** for the Streaming Regev RNS experiments on `ibm_marrakesh` (156 qubits). All experiments can be replayed from **archived raw QPU bitstrings** without any IBM Quantum credentials.

## What This Bundle Proves

| Report JSON | Job ID | What It Proves |
|---|---|---|
| `part4_ibm_hardware_report.json` | `dc9dg2co36ts73d2es90` | Regev N=15 streaming IQPE: top 2 outcome fraction **986/1024 >= 0.96** on real hardware |
| `part7_ibm_scaled_qpu_report.json` | `dc9vgoko36ts73d3bd2g` | **N=21** order-2 peak 262/512, gcd=7; **d=4** parity 371/512; **d=8** fpylll recovers (3,5); **d=16** parity 45/512; **d=46** parity 0/512, fpylll-confirmed non-trivial failure, all 15 triple rates in [0.539, 0.727] |
| `part7_d46_audit_evidence.json` | `dc9vgoko36ts73d3bd2g` | Full untruncated count dictionaries per circuit + d8 independent generator verification + d46 per-triple parity rates |
| `part8_ibm_followup_report.json` | `dca2cno6hquc73a6r8b0` | Bell F >= 0.969; **d=4 distinct-generator holdout** >= 0.688, Z >= 17.0; **d=8 holdout** >= 0.824, Z >= 29.3; **RNS 3-channel** train-vs-heldout Bhattacharyya >= 0.99, mod3 retention >= 0.92 |

## Hardware & Software Environment

### Tested Hardware

The archived QPU shots were collected on:
- **IBM Quantum backend:** `ibm_marrakesh` (156 qubits, Heron r2 architecture, native basis `cz, id, rz, sx, x, xslow`)
- **IBM Runtime version:** 0.52.1
- **Qiskit version:** 2.6.3

### Software Dependencies (pinned, no IBM credentials needed for replay)

```
qiskit==2.6.3
qiskit-ibm-runtime==0.52.1
fpylll==0.6.4
cysignals==1.12.6
numpy==2.5.5
scipy==1.18.1
pydantic==2.14.4
```

Also requires:
- **Rust** (>= 1.70) for the `rust_regev` crate (tested with `cargo test`)
- **gcc / g++** or **clang** (for fpylll/cysignals C extension compilation)
- **GMP + MPFR** development headers (for fpylll: `libgmp-dev`, `libmpfr-dev` on Debian/Ubuntu)

### OS Compatibility

Tested on Ubuntu 22.04 / 24.04 LTS x86_64. Should work on macOS ARM/Intel with Homebrew-installed `gmp`, `mpfr`, and python via brew. On Windows, use WSL2.

## How to Reproduce

### Quick Start (offline, no API keys)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies (fpylll needs gmp/mpfr headers)
pip install -r requirements.txt

# 3. Run all offline validations + zero-trust QPU replay + Rust tests (~50s)
./reproduce_all.sh

# 4. Optionally also re-run the full standalone d=46 proved-MPFR solver (~3.5 min)
./reproduce_all.sh --full
```

### What Each Command Does

| Command | What It Verifies |
|---|---|
| `python3 verify_reproducibility.py` | Zero-trust replay of *all* archived raw QPU bitstrings — recomputes Part 4, Part 7 (`fpylll` on `d=8`/`d=46`), and Part 8 (`Bell ZZ/XX`, `distinct d=4` & `d=8` held-out splits via fresh `fpylll` reductions, `3-ch RNS`) directly from raw shots. |
| `python3 ibm_scaled_validation.py --sim-only` | Runs the Part 7 simulated validations (Bell anchor, N=21, d=4/8/16/46) using the deterministic solver path. |
| `python3 ibm_followup_validation.py --sim-only` | Runs the Part 8 holdout/chronological-split validations in simulation mode. |
| `python3 d46_fpylll_solver.py` | Runs frozen d=46 instance acceptance tests using fpylll BKZ lattice reduction. |
| `cd rust_regev && cargo test && cargo build --release` | Builds and tests the Rust acceleration crate. |

### Step-by-Step Verification

```bash
python3 verify_reproducibility.py          # MUST pass for reproducibility claim
python3 step1_validate_fix.py              # Reports consistency
python3 ibm_scaled_validation.py --sim-only
python3 ibm_followup_validation.py --sim-only
python3 d46_fpylll_solver.py               # Acceptance tests only (fast)
```

## Important Notes

1. **No IBM API keys needed.** All archived bitstrings live in the `part*_*.json` files. The `--sim-only` flags bypass all QPU submission calls.
2. **fpylll requires GMP/MPFR.** On Ubuntu: `sudo apt install libgmp-dev libmpfr-dev`. On macOS: `brew install gmp mpfr`.
3. **Cross-platform Rust.** If `cargo test` fails, ensure Rust is installed via `rustup`.
4. **Determinism.** fpylll's LLL/BKZ with fixed seed yields deterministic results. The archived reports include the exact random seeds used.
5. **Zero-trust design.** `verify_reproducibility.py` imports only the statistical/solver primitives to recompute every metric, binomial Z-score, and `fpylll` reduction fresh from `part7_d46_audit_evidence.json` (`full_untruncated_counts`) and `part8_ibm_followup_report.json` (`raw_bitstrings_by_circuit`), ignoring precomputed summary fields.

## File Structure

```
.
requirements.txt               # Pinned Python dependencies
reproduce_all.sh               # Single-command reproduction
verify_reproducibility.py      # Offline zero-trust verifier
part4_ibm_hardware_report.json # Raw QPU counts — dc9dg2co36ts73d2es90
part7_ibm_scaled_qpu_report.json # Scaled experiment report — dc9vgoko36ts73d3bd2g
part7_d46_audit_evidence.json  # Full untruncated counts + d46 triple audit
part8_ibm_followup_report.json # Followup holdout report — dca2cno6hquc73a6r8b0
ibm_hardware_validation.py     # Part 4 source (archived, replays sim-only)
ibm_scaled_validation.py       # Part 7 source (archived, replays sim-only)
ibm_followup_validation.py     # Part 8 source (archived, replays sim-only)
d46_fpylll_solver.py          # Frozen d=46 lattice solver
step1_validate_fix.py          # JSON validation
rust_regev/                    # Rust acceleration crate
CITATION.cff                   # Citation metadata
REPRODUCE.md                   # This file
```

## Citation

If you reproduce or reference these results, please cite the repository using the metadata in `CITATION.cff`.

## License

See LICENSE file in repository root.