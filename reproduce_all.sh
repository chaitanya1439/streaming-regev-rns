#!/usr/bin/env bash
set -euo pipefail

# =====================================================================
#  reproduce_all.sh — Single-Command End-to-End Reproduction Script
#
#  Runs ALL verifications offline using archived raw QPU bitstrings,
#  exact dynamic Statevector simulations, fpylll MPFR lattice reduction,
#  independent Python arbitrary-precision RNS CRT cross-checks, and
#  Rust unit tests/release binary. ZERO IBM credentials required.
#
#  Usage:
#    ./reproduce_all.sh           # standard suite (~2m; runs all Python + 20 Rust tests)
#    ./reproduce_all.sh --full    # also re-generates standalone d46_fpylll_solver.py report
# =====================================================================

cd "$(dirname "$0")"

if [ -d .venv ]; then
    echo "[reproduce] Activating .venv..."
    source .venv/bin/activate
fi

python3 -c "import qiskit, fpylll, numpy, scipy; print(f'qiskit={qiskit.__version__} fpylll=OK numpy={numpy.__version__}')"

rval=0

echo ""
echo "========================================================================"
echo "  Step 1: step1_validate_fix.py"
echo "========================================================================"
python3 step1_validate_fix.py || { echo "FAILED: step1_validate_fix.py"; rval=1; }

echo ""
echo "========================================================================"
echo "  Step 2: ibm_scaled_validation.py --sim-only (Part 7 ideal 7 circuits)"
echo "========================================================================"
python3 ibm_scaled_validation.py --sim-only || { echo "FAILED: ibm_scaled_validation.py"; rval=1; }

echo ""
echo "========================================================================"
echo "  Step 3: ibm_followup_validation.py --sim-only (Part 8 ideal 5 circuits)"
echo "========================================================================"
python3 ibm_followup_validation.py --sim-only || { echo "FAILED: ibm_followup_validation.py"; rval=1; }

echo ""
echo "========================================================================"
echo "  Step 4: verify_reproducibility.py (Zero-trust raw QPU replay Parts 4,7,8,9)"
echo "========================================================================"
python3 verify_reproducibility.py || { echo "FAILED: verify_reproducibility.py"; rval=1; }

echo ""
echo "========================================================================"
echo "  Step 5: rns_independent_crosscheck.py (256-prime RNS CRT vs Python big ints)"
echo "========================================================================"
python3 rns_independent_crosscheck.py || { echo "FAILED: rns_independent_crosscheck.py"; rval=1; }

if [ "${1:-}" = "--full" ]; then
    echo ""
    echo "========================================================================"
    echo "  Step 6: d46_fpylll_solver.py (Full 6/6 zero-noise + 3/3 noisy MPFR)"
    echo "========================================================================"
    python3 d46_fpylll_solver.py || { echo "FAILED: d46_fpylll_solver.py"; rval=1; }
fi

echo ""
echo "========================================================================"
echo "  Step 7: cd rust_regev && cargo test && cargo build --release"
echo "========================================================================"
cd rust_regev
cargo test --quiet || { echo "FAILED: cargo test"; rval=1; }
cargo build --release --quiet || { echo "FAILED: cargo build --release"; rval=1; }
cd ..

echo ""
echo "========================================================================"
if [ "$rval" -eq 0 ]; then
    echo "  ALL REPRODUCTION CHECKS PASSED"
    echo "========================================================================"
else
    echo "  SOME CHECKS FAILED (see above)"
    echo "========================================================================"
fi
exit "$rval"
