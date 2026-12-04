#!/usr/bin/env python3
"""Fast Toffoli arithmetic tests using classical bit-vector simulation.
Since Toffoli circuits are classical (only {x,cx,ccx}), we can simulate
using bit-vectors instead of quantum statevectors — O(ops * n_qubits).

Tests N in [15, 21, 35, 77, 143] with ctrl_mod_mul in < 1s total.
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qiskit import QuantumCircuit, QuantumRegister
from toffoli_arith import mcx_ccx, ctrl_add_const, ctrl_cmp_lt_const, ctrl_add_mod_n, ctrl_mod_mul
from clifford_toffoli_rns import assert_clifford_toffoli


def classical_sim(qc, qubits_of_interest):
    """Classical simulation of {x,cx,ccx} circuit using bit-vectors.
    Returns {q: bit_value} for all qubits.
    
    Since the circuit has no superposition/h, starting from a computational
    basis state produces a computational basis state.
    """
    nq = qc.num_qubits
    qmap = {q: i for i, q in enumerate(qc.qubits)}
    bits = [0] * nq  # start from |0...0>
    
    for inst in qc.data:
        op = inst.operation
        op_name = op.name.lower()
        if op_name == 'barrier':
            continue
        qargs = [qmap[q] for q in inst.qubits]
        if op_name == 'x':
            bits[qargs[0]] ^= 1
        elif op_name == 'cx':
            ctrl, tgt = qargs
            if bits[ctrl]:
                bits[tgt] ^= 1
        elif op_name == 'ccx':
            c1, c2, t = qargs
            if bits[c1] and bits[c2]:
                bits[t] ^= 1
        elif op_name == 'h':
            # No h gates in {x,cx,ccx} circuits
            pass
    
    result = {}
    for q in qubits_of_interest:
        result[q] = bits[qmap[q]]
    return result, bits


def get_reg_val_classical(qc, qubits):
    """Extract LSB-first register value using classical simulation."""
    qmap = {q: i for i, q in enumerate(qc.qubits)}
    _, bits = classical_sim(qc, [])
    val = 0
    for k, q in enumerate(qubits):
        if bits[qmap[q]]:
            val |= (1 << k)
    return val


# Test cases covering N in [15, 21, 35, 77, 143]
TEST_CASES = [
    (15, 2, 7, 14),
    (15, 4, 2, 8),
    (15, 11, 3, 3),
    (21, 5, 2, 10),
    (21, 2, 5, 10),
    (35, 3, 11, 33),
    (35, 12, 3, 1),
    (77, 10, 2, 20),
    (77, 5, 5, 25),
    (143, 5, 2, 10),
    (143, 7, 3, 21),
]


def test_ctrl_mod_mul_all():
    """Test ctrl_mod_mul on all N values."""
    for N, a, y_in, y_exp in TEST_CASES:
        n = N.bit_length()
        extra_q = max(6, n)
        
        ctrl_r = QuantumRegister(1, 'ctrl')
        y_r = QuantumRegister(n, 'y')
        acc_r = QuantumRegister(n, 'acc')
        cmp_r = QuantumRegister(1, 'cmp')
        sign_r = QuantumRegister(1, 'sign')
        scratch_r = QuantumRegister(1, 'scratch')
        extra_r = QuantumRegister(extra_q, 'extra')
        qc = QuantumCircuit(ctrl_r, y_r, acc_r, cmp_r, sign_r, scratch_r, extra_r)
        for k in range(n):
            if (y_in >> k) & 1:
                qc.x(y_r[k])
        qc.x(ctrl_r[0])
        acc_ext = list(acc_r[:n]) + [sign_r[0]]
        ctrl_mod_mul(qc, ctrl_r[0], list(y_r), acc_ext,
                     sign_r[0], cmp_r[0], a, N)
        try:
            assert_clifford_toffoli(qc)
        except ValueError as e:
            print(f'N={N} a={a}: Clifford+Toffoli check FAIL: {e}')
            return False
        y_val = get_reg_val_classical(qc, list(y_r))
        ok = (y_val == y_exp)
        status = 'PASS' if ok else f'FAIL (got {y_val})'
        print(f'N={N:3d} a={a:2d} y_in={y_in:2d}: y={y_val:2d} exp={y_exp:2d} {status}')
        if not ok:
            return False
    print('ctrl_mod_mul: ALL PASS')
    return True


def test_ctrl_add_const():
    """Test ctrl_add_const with minimal cases."""
    for n_bits in [3, 4]:
        for C in [1, 3, 7]:
            if C >= (1 << n_bits):
                continue
            for y_init in [0, 5, (1 << n_bits) - 1]:
                qr = QuantumRegister(2 + n_bits + 4, 'q')
                qc = QuantumCircuit(qr)
                ctrl = qr[0]
                reg = list(qr[1:1+n_bits])
                dirty = list(qr[1+n_bits:])
                for k in range(n_bits):
                    if (y_init >> k) & 1:
                        qc.x(reg[k])
                qc.x(ctrl)
                ctrl_add_const(qc, [ctrl], reg, C, dirty)
                y_val = get_reg_val_classical(qc, reg)
                expected = (y_init + C) % (1 << n_bits)
                if y_val != expected:
                    print(f'FAIL add: n={n_bits} y_init={y_init} C={C}: got {y_val} exp {expected}')
                    return False
    print('ctrl_add_const: ALL PASS')
    return True


def test_ctrl_cmp_lt_const():
    """Test ctrl_cmp_lt_const with minimal cases."""
    for n_bits in [3, 4]:
        for C in [5, 9, 13]:
            if C >= (1 << n_bits):
                continue
            for y_init in [2, 7, (1 << n_bits) - 1]:
                qr = QuantumRegister(2 + n_bits + 1 + 1 + 4, 'q')
                qc = QuantumCircuit(qr)
                ctrl = qr[0]
                reg = list(qr[1:1+n_bits])
                sign_q = qr[1+n_bits]
                flag = qr[2+n_bits]
                dirty = list(qr[3+n_bits:])
                for k in range(n_bits):
                    if (y_init >> k) & 1:
                        qc.x(reg[k])
                qc.x(ctrl)
                ctrl_cmp_lt_const(qc, [ctrl], reg, sign_q, C, flag, dirty)
                flag_val = get_reg_val_classical(qc, [flag])
                expected = 1 if y_init < C else 0
                if flag_val != expected:
                    print(f'FAIL cmp: n={n_bits} y={y_init} C={C}: got flag={flag_val} exp={expected}')
                    return False
    print('ctrl_cmp_lt_const: ALL PASS')
    return True


if __name__ == '__main__':
    t0 = time.time()
    ok = test_ctrl_add_const()
    ok &= test_ctrl_cmp_lt_const()
    ok &= test_ctrl_mod_mul_all()
    elapsed = time.time() - t0
    print(f'\nTotal: {elapsed:.3f}s (must be < 5s)')
    sys.exit(0 if ok else 1)
