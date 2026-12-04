#!/usr/bin/env python3
"""toffoli_arith.py -- Pure Clifford+Toffoli ({x,cx,ccx}) LSB-first modular arithmetic.
LSB-FIRST: q[0]=2^0, q[k]=2^k. Uses Barenco V-chain decomposition
for multi-controlled Toffoli gates. No h,s,t,UnitaryGate.

OPTIMIZATION: ctrl_cmp_lt_const steps 1 and 3 use ctrls=[] (unconditional add)
to remove ~2x control qubits from every mcx_ccx inside compare.
"""
from __future__ import annotations
from typing import List
from qiskit import QuantumCircuit
from qiskit.circuit import Qubit

# ---------------------------------------------------------------------------
# 1. Barenco V-chain mcx_ccx: strictly {x, cx, ccx}
# ---------------------------------------------------------------------------

def mcx_ccx(qc: QuantumCircuit, ctrls: List[Qubit], target: Qubit,
            dirty_pool: List[Qubit]) -> None:
    """Multi-controlled Toffoli via Barenco V-chain (strictly {x, cx, ccx})."""
    avail = [q for q in dirty_pool if q != target and q not in ctrls]
    n = len(ctrls)
    if n == 0:
        qc.x(target)
    elif n == 1:
        qc.cx(ctrls[0], target)
    elif n == 2:
        qc.ccx(ctrls[0], ctrls[1], target)
    elif len(avail) >= n - 2:
        anc = avail[:n - 2]
        qc.ccx(ctrls[0], ctrls[1], anc[0])
        for i in range(2, n - 1):
            qc.ccx(ctrls[i], anc[i - 2], anc[i - 1])
        qc.ccx(ctrls[n - 1], anc[n - 3], target)
        for i in range(n - 4, -1, -1):
            qc.ccx(ctrls[i + 2], anc[i], anc[i + 1])
        qc.ccx(ctrls[0], ctrls[1], anc[0])
    elif len(avail) >= 1:
        scratch = avail[0]
        remaining = [q for q in avail if q != scratch]
        qc.ccx(ctrls[0], ctrls[1], scratch)
        mcx_ccx(qc, [scratch] + ctrls[2:], target, remaining)
        qc.ccx(ctrls[0], ctrls[1], scratch)
    else:
        raise ValueError(
            f"mcx_ccx: n={n} controls but only {len(avail)} avail "
            f"dirty qubits (need >= {n-2} or >=1 for recursive). "
            f"Total qubits = {len(qc.qubits)}"
        )

def _filter_dirty(dirty_pool: List[Qubit], reserved: List[Qubit]) -> List[Qubit]:
    reserved_set = set(reserved)
    return [q for q in dirty_pool if q not in reserved_set]

# ---------------------------------------------------------------------------
# 2. Pure LSB-first arithmetic: all gates are {x, cx, ccx}
# ---------------------------------------------------------------------------

def ctrl_add_const(qc: QuantumCircuit, ctrls: List[Qubit],
                   reg: List[Qubit], C: int,
                   dirty_pool: List[Qubit]) -> None:
    """LSB-first: if all ctrls=1, reg += C (mod 2**len(reg))."""
    w = len(reg)
    C_mod = C % (1 << w)
    for k in range(w):
        if (C_mod >> k) & 1:
            for j in range(w - 1, k - 1, -1):
                c_list = list(ctrls) + list(reg[k:j])
                avail = [q for q in dirty_pool if q != reg[j] and q not in c_list]
                mcx_ccx(qc, c_list, reg[j], avail)

def ctrl_sub_const(qc: QuantumCircuit, ctrls: List[Qubit],
                   reg: List[Qubit], C: int,
                   dirty_pool: List[Qubit]) -> None:
    """LSB-first: if all ctrls=1, reg -= C (mod 2**len(reg))."""
    w = len(reg)
    delta = (1 << w) - (C % (1 << w))
    ctrl_add_const(qc, ctrls, reg, delta, dirty_pool)

# ---------------------------------------------------------------------------
# 2b. Optimized ctrl_cmp_lt_const: steps 1 & 3 pass ctrls=[] (unconditional)
# ---------------------------------------------------------------------------

def ctrl_cmp_lt_const(qc: QuantumCircuit, ctrls: List[Qubit],
                       reg: List[Qubit], sign_q: Qubit,
                       C: int, flag: Qubit,
                       dirty_pool: List[Qubit]) -> None:
    """LSB-first: if all ctrls=1 and (full_nplus1bit_val < C): flip flag.
    sign_q = bit n (carry bit), guaranteed 0 on entry.
    w = len(reg) = n, with 0 <= V < 2^n.

    OPTIMIZATION: Steps 1 (add 2^n - C) and 3 (add C back) pass ctrls=[]
    because they operate unconditionally on ext, and step 2 uses
    list(ctrls) + [sign_q] -> flag to enforce the controlled nature.
    This removes 1 control from every mcx_ccx inside compare, cutting Toffolis ~2x.
    """
    w = len(reg)
    if C <= 0:
        return
    if C >= (1 << w):
        mcx_ccx(qc, ctrls, flag, dirty_pool)
        return
    ext = list(reg) + [sign_q]
    safe_dirty = _filter_dirty(dirty_pool, ext + list(ctrls) + [flag])

    # Step 1: ext += (2^n - C) unconditionally (ctrls=[])
    # sign_q = 0 initially, so ext value = reg initially
    delta = (1 << w) - C
    ctrl_add_const(qc, [], ext, delta, safe_dirty)
    # Now sign_q = 1 iff reg >= C

    # Step 2: if all ctrls=1 AND sign_q=1, flip flag
    qc.x(sign_q)
    mcx_ccx(qc, ctrls + [sign_q], flag, safe_dirty)
    qc.x(sign_q)

    # Step 3: ext += C unconditionally (ctrls=[]), restores ext to reg, sign_q=0
    ctrl_add_const(qc, [], ext, C, safe_dirty)

# ---------------------------------------------------------------------------
# 3. ctrl_add_mod_n: uses sign_q as overflow bit
# ---------------------------------------------------------------------------

def ctrl_add_mod_n(qc: QuantumCircuit, ctrls: List[Qubit],
                   reg: List[Qubit], ov: Qubit,
                   sign_q: Qubit,
                   C: int, N: int, cmp_flag: Qubit,
                   dirty_pool: List[Qubit]) -> None:
    """LSB-first: if all ctrls=1, reg = (reg + C) mod N.
    Uses acc_ext = reg[0..n-1] + [ov] (n+1 bits).
    ov = sign_q (overflow bit) used inside ctrl_cmp_lt_const.
    sign_q (aliased to ov) passed explicitly to ctrl_cmp_lt_const.
    """
    n = len(reg)
    C_mod = C % N
    if C_mod == 0:
        return
    acc_ext = list(reg) + [ov]
    safe_dirty = _filter_dirty(dirty_pool, list(ctrls) + acc_ext + [cmp_flag])
    if len(safe_dirty) == 0 and len(dirty_pool) > 0:
        safe_dirty = _filter_dirty(dirty_pool, list(ctrls) + [ov, cmp_flag])

    # Step 1: acc_ext += C_mod (n+1-bit)
    ctrl_add_const(qc, ctrls, acc_ext, C_mod, safe_dirty)
    # Step 2: check if acc_ext >= N
    ctrl_cmp_lt_const(qc, ctrls, reg, sign_q, N, cmp_flag, safe_dirty)
    mcx_ccx(qc, ctrls, cmp_flag, safe_dirty)
    # Step 3: if cmp_flag, subtract N
    ctrl_sub_const(qc, [cmp_flag], acc_ext, N, safe_dirty)
    # Step 4: uncompute cmp_flag (compare against C_mod instead of N)
    ctrl_cmp_lt_const(qc, ctrls, reg, sign_q, C_mod, cmp_flag, safe_dirty)
    mcx_ccx(qc, ctrls, cmp_flag, safe_dirty)

# ---------------------------------------------------------------------------
# 4. ctrl_mod_mul: uses sign_q (ov) across ctrl_add_mod_n calls
# ---------------------------------------------------------------------------

def ctrl_mod_mul(qc: QuantumCircuit, ctrl: Qubit, y_reg: List[Qubit],
                 acc_ext: List[Qubit], ov: Qubit, cmp_flag: Qubit,
                 a: int, N: int) -> None:
    """LSB-first: if ctrl=1: y_reg = (y_reg * a) mod N.
    acc_ext = reg[0..n-1] + [ov] = n+1 qubits (holds intermediate artifact).
    ov = sign_q = n+1-th bit of acc_ext, guaranteed 0 on entry.
    Dirty pool must provide at least 1 scratch qubit + 2 extra for V-chain.
    """
    n = len(y_reg)
    acc_reg = list(acc_ext[:n])
    all_qubits = list(qc.qubits)
    # sign_q = ov (the n+1-th bit of acc_ext)
    sign_q = ov
    # Find scratch from qubits not in acc_ext or y_reg or ctrl/ov/cmp
    acc_ext_set = set(acc_ext)
    y_reg_set = set(y_reg)
    reserved_mul = set([ctrl, ov, cmp_flag])
    scratch = None
    global_dirty = []
    for q in all_qubits:
        if q in reserved_mul or q in acc_ext_set or q in y_reg_set:
            continue
        if scratch is None:
            scratch = q
        else:
            global_dirty.append(q)
    if scratch is None:
        raise ValueError("ctrl_mod_mul: no qubit for scratch")

    # Forward: acc += y * a mod N
    for k in range(n):
        ak = (a * (1 << k)) % N
        if ak == 0:
            continue
        mcx_ccx(qc, [ctrl, y_reg[k]], scratch, global_dirty)
        ctrl_add_mod_n(qc, [scratch], acc_reg, ov, sign_q, ak, N, cmp_flag, global_dirty)
        mcx_ccx(qc, [ctrl, y_reg[k]], scratch, global_dirty)

    # CSWAP between y_reg and acc_reg
    for j in range(n):
        mcx_ccx(qc, [ctrl, y_reg[j]], acc_reg[j], global_dirty)
        mcx_ccx(qc, [ctrl, acc_reg[j]], y_reg[j], global_dirty)
        mcx_ccx(qc, [ctrl, y_reg[j]], acc_reg[j], global_dirty)

    # Uncompute using y_reg (now holds y*a) and subtract a_inv*2^k from acc
    a_inv = pow(a, -1, N)
    for k in range(n):
        ak_inv = (a_inv * (1 << k)) % N
        if ak_inv == 0:
            continue
        mcx_ccx(qc, [ctrl, y_reg[k]], scratch, global_dirty)
        ctrl_add_mod_n(qc, [scratch], acc_reg, ov, sign_q,
                       (N - ak_inv) % N, N, cmp_flag, global_dirty)
        mcx_ccx(qc, [ctrl, y_reg[k]], scratch, global_dirty)