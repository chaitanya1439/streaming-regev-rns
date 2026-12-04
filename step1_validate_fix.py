#!/usr/bin/env python3
"""STEP 1: Validate SparseStatevector and ctrl_mod_mul fixes.

Tests:
1. SparseStatevector matches Qiskit Statevector.from_instruction(qc) (diff < 1e-12)
   across 20 random {h,s,sdg,t,tdg,x,z,cx,ccx} circuits.
2. ctrl_mod_mul outputs y_reg = (a * y_in) mod N for 12 test cases.
"""

import sys
import os
import time
import math
import random
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from clifford_toffoli_rns import SparseStatevector, StatevectorTrajectorySimulator
from toffoli_arith import ctrl_mod_mul

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector as QiskitStatevector


def test_sparse_statevector():
    """Part 1: Test SparseStatevector matches Qiskit Statevector."""
    print("\n--- Part 1: SparseStatevector vs Qiskit Statevector ---")
    rng = random.Random(42)
    all_pass = True
    
    gates = ['h', 's', 'sdg', 't', 'tdg', 'x', 'z', 'cx', 'ccx']
    
    for test_idx in range(20):
        n = rng.randint(3, 6)
        depth = rng.randint(1, 12)
        
        qc = QuantumCircuit(n)
        sv = SparseStatevector(n)
        
        qiskit_sv = QiskitStatevector.from_label('0' * n)
        
        for _ in range(depth):
            gate = rng.choice(gates)
            qargs = []
            if gate == 'h':
                q = rng.randint(0, n - 1)
                qargs = [q]
                qc.h(q)
                sv._apply_h(q)
            elif gate == 's':
                q = rng.randint(0, n - 1)
                qargs = [q]
                qc.s(q)
                sv._apply_s(q)
            elif gate == 'sdg':
                q = rng.randint(0, n - 1)
                qargs = [q]
                qc.sdg(q)
                sv._apply_sdg(q)
            elif gate == 't':
                q = rng.randint(0, n - 1)
                qargs = [q]
                qc.t(q)
                sv._apply_t(q)
            elif gate == 'tdg':
                q = rng.randint(0, n - 1)
                qargs = [q]
                qc.tdg(q)
                sv._apply_tdg(q)
            elif gate == 'x':
                q = rng.randint(0, n - 1)
                qargs = [q]
                qc.x(q)
                sv._apply_x(q)
            elif gate == 'z':
                q = rng.randint(0, n - 1)
                qargs = [q]
                qc.z(q)
                sv._apply_z(q)
            elif gate == 'cx':
                ctrl = rng.randint(0, n - 1)
                tgt = rng.randint(0, n - 1)
                while tgt == ctrl:
                    tgt = rng.randint(0, n - 1)
                qargs = [ctrl, tgt]
                qc.cx(ctrl, tgt)
                sv._apply_cx(ctrl, tgt)
            elif gate == 'ccx':
                c1 = rng.randint(0, n - 1)
                c2 = rng.randint(0, n - 1)
                while c2 == c1:
                    c2 = rng.randint(0, n - 1)
                tgt = rng.randint(0, n - 1)
                while tgt == c1 or tgt == c2:
                    tgt = rng.randint(0, n - 1)
                qargs = [c1, c2, tgt]
                qc.ccx(c1, c2, tgt)
                sv._apply_ccx(c1, c2, tgt)
        
        qiskit_sv = QiskitStatevector.from_instruction(qc)
        
        # Compare
        nq = n
        max_diff = 0.0
        for idx in range(1 << nq):
            val1 = sv.data.get(idx, 0.0)
            val2 = qiskit_sv[idx]
            diff = abs(val1 - val2)
            if diff > max_diff:
                max_diff = diff
        
        ok = max_diff < 1e-12
        status = "PASS" if ok else "FAIL"
        print(f"  Test {test_idx:2d}: n={n} d={depth:2d} max_diff={max_diff:.2e} {status}")
        all_pass = all_pass and ok
    
    print(f"\n  Result: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    return all_pass


def test_ctrl_mod_mul():
    """Part 2: Test ctrl_mod_mul with SparseStatevector."""
    print("\n--- Part 2: ctrl_mod_mul using SparseStatevector ---")
    
    test_cases = [
        (15, 11, 3, 3),
        (21, 5, 2, 10),
        (21, 2, 5, 10),
        (35, 3, 11, 33),
        (35, 12, 3, 1),
        (77, 10, 2, 20),
        (77, 5, 5, 25),
        (143, 5, 2, 10),
        (143, 7, 3, 21),
        (143, 2, 12, 24),
    ]
    
    all_pass = True
    t0 = time.time()
    for N, a, y_in, y_exp in test_cases:
        n = N.bit_length()
        # Need enough dirty qubits for recursive mcx_ccx decomposition
        # n controls in ctrl_add_const need at least n-2 dirty for V-chain
        n_total = 1 + n + n + 1 + 1 + 1 + max(8, n + 2)
        
        ctrl_r = QuantumRegister(1, 'ctrl')
        y_r = QuantumRegister(n, 'y')
        acc_r = QuantumRegister(n, 'acc')
        cmp_r = QuantumRegister(1, 'cmp')
        sign_r = QuantumRegister(1, 'sign')
        scratch_r = QuantumRegister(1, 'scratch')
        extra_q = n_total - (1 + n + n + 1 + 1 + 1 + 1)
        if extra_q < 0:
            extra_q = 0
        extra_r = QuantumRegister(extra_q, 'extra')
        qc = QuantumCircuit(ctrl_r, y_r, acc_r, cmp_r, sign_r, scratch_r, extra_r)
        
        for k in range(n):
            if (y_in >> k) & 1:
                qc.x(y_r[k])
        qc.x(ctrl_r[0])
        
        acc_ext = list(acc_r[:n]) + [sign_r[0]]
        ctrl_mod_mul(qc, ctrl_r[0], list(y_r), acc_ext,
                     sign_r[0], cmp_r[0], a, N)
        
        # Simulate via SparseStatevector
        sim = StatevectorTrajectorySimulator(seed=42)
        result = sim.run(qc, shots=1)
        
        sv = result['final_state']
        if sv is None:
            # Use sim.sv.data directly when too sparse for to_statevector
            max_idx = max(sim.sv.data.items(), key=lambda kv: abs(kv[1]))[0]
        else:
            probs = np.abs(sv.data)**2
            max_idx = np.argmax(probs)
        
        # Parse the y_reg value from the bitstring
        nq = qc.num_qubits
        y_val = 0
        for k, q in enumerate(y_r):
            bit_pos = list(qc.qubits).index(q)
            bit_pos = nq - 1 - bit_pos  # Qiskit little-endian
            y_val |= (int(format(max_idx, f'0{nq}b')[bit_pos]) << k)
        
        ok = (y_val == y_exp)
        status = "PASS" if ok else "FAIL"
        print(f"  N={N:3d} a={a:2d} y_in={y_in:2d} y_out={y_val:2d} exp={y_exp:2d} {status}")
        all_pass = all_pass and ok
    
    dt = time.time() - t0
    print(f"  Time: {dt:.3f}s")
    print(f"\n  Result: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    return all_pass


if __name__ == '__main__':
    print("=" * 60)
    print("STEP 1: Validate SparseStatevector and ctrl_mod_mul fixes")
    print("=" * 60)
    
    pass1 = test_sparse_statevector()
    pass2 = test_ctrl_mod_mul()
    
    print(f"\n{'=' * 60}")
    print(f"OVERALL: {'ALL PASS' if pass1 and pass2 else 'SOME FAILED'}")
    print(f"{'=' * 60}")
    
    sys.exit(0 if pass1 and pass2 else 1)
