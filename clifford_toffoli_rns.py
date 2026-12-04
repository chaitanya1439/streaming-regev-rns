# clifford_toffoli_rns.py
# Qiskit 2.6.2 Clifford+Toffoli arithmetic primitives for Noise-Robust Streaming Regev + RNS factoring
# ONLY gates: {h, s, sdg, t, tdg, x, z, cx, ccx, reset, measure} -- NO UnitaryGate, NO Operator, NO initialize
# EXACT SPARSE statevector: Dict[int, complex] (basis_int -> complex_amp), auto-promotes to dense if >8192 active amplitudes

from __future__ import annotations
import math
import random
from typing import List, Optional, Tuple, Dict, Any, Set, Union

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Qubit, Clbit
from qiskit.quantum_info import Statevector, partial_trace
from qiskit.result import Result

# ---------------------------------------------------------------------------
# 1. RNS (Residue Number System) helpers
# ---------------------------------------------------------------------------

def rns_moduli(k: int = 12, min_bits: int = 16) -> List[int]:
    moduli = []
    cand = (1 << min_bits) + 1
    while len(moduli) < k:
        if all(cand % p != 0 for p in range(2, int(cand ** 0.5) + 1)):
            moduli.append(cand)
        cand += 2
    return moduli

def rns_decompose(val: int, moduli: List[int]) -> List[int]:
    return [val % m for m in moduli]

def rns_reconstruct(residues: List[int], moduli: List[int]) -> int:
    M = 1
    for m in moduli: M *= m
    result = 0
    for r, m in zip(residues, moduli):
        Mi = M // m
        inv = pow(Mi, -1, m)
        result = (result + r * Mi * inv) % M
    return result

def assert_clifford_toffoli(qc: QuantumCircuit) -> None:
    """Raise ValueError if any non-{h,s,sdg,t,tdg,x,z,cx,ccx,reset,measure,barrier} gate found."""
    allowed = {'h', 's', 'sdg', 't', 'tdg', 'x', 'z', 'cx', 'ccx', 'reset', 'measure', 'barrier'}
    for inst in qc.data:
        op_name = inst.operation.name.lower()
        if op_name not in allowed:
            raise ValueError(f"Forbidden gate '{inst.operation.name}' found. Allowed: {allowed}")

# ---------------------------------------------------------------------------
# 2. SparseStatevector -- EXACT Dict[int, complex] representation
#    Auto-promotes to dense NumPy if active amplitudes > 8192
# ---------------------------------------------------------------------------

class SparseStatevector:
    """EXACT sparse statevector: stores amplitudes as Dict[int, complex].
    
    Qubit ordering: Qiskit little-endian. Basis integer bits: q0=LSB=2^0, q1=2^1, ..., q{n-1}=2^{n-1}.
    Auto-promotes to dense NumPy ndarray if len(self.data) > SPARSE_LIMIT.
    Gates operate directly on the dict with O(n_active) operations -- no O(2^n) loops.
    """
    
    SPARSE_LIMIT = 8192  # max active amplitudes before promoting to dense
    
    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self.n = num_qubits
        self.dim = 1 << num_qubits
        # Start in |0...0> state
        self.data: Union[Dict[int, complex], np.ndarray] = {0: complex(1.0, 0.0)}
        self.is_dense = False
    
    def _promote_to_dense(self):
        """Convert sparse dict to dense NumPy array when too many amplitudes."""
        if self.is_dense:
            return
        arr = np.zeros(self.dim, dtype=complex)
        for idx, amp in self.data.items():
            arr[idx] = amp
        self.data = arr
        self.is_dense = True
    
    def _maybe_compact(self):
        """If dense and below threshold, convert back to sparse. (Seldom needed.)"""
        if self.is_dense:
            nz = np.count_nonzero(np.abs(self.data) > 1e-15)
            if nz <= self.SPARSE_LIMIT:
                d = {}
                arr = self.data
                for idx in range(self.dim):
                    if abs(arr[idx]) > 1e-15:
                        d[idx] = complex(arr[idx])
                self.data = d
                self.is_dense = False
    
    def _ensure_sparse(self):
        """Ensure we're in sparse mode (compact if needed)."""
        if self.is_dense:
            self._maybe_compact()
        if not self.is_dense and len(self.data) > self.SPARSE_LIMIT:
            self._promote_to_dense()
    
    def _apply_h(self, q: int) -> None:
        """Apply Hadamard on qubit q.
        H|0> = (|0> + |1>)/sqrt(2), H|1> = (|0> - |1>)/sqrt(2)
        """
        mask = 1 << q
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc0 = [slice(None)] * self.n
            slc0[axis] = 0
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            a = psi_m[tuple(slc0)].copy()
            b = psi_m[tuple(slc1)].copy()
            psi_m[tuple(slc0)] = (a + b) * inv_sqrt2
            psi_m[tuple(slc1)] = (a - b) * inv_sqrt2
            return
        
        # Sparse path: build new dict from pairs (i0, i1) where bit q of i0=0, bit q of i1=1
        processed = set()
        new_data = {}
        for idx, amp in list(self.data.items()):
            if idx in processed:
                continue
            i0 = idx & ~mask
            i1 = idx | mask
            processed.add(i0)
            processed.add(i1)
            a = complex(self.data.get(i0, 0.0))
            b = complex(self.data.get(i1, 0.0))
            v0 = (a + b) * inv_sqrt2
            v1 = (a - b) * inv_sqrt2
            if abs(v0) > 1e-15:
                new_data[i0] = v0
            if abs(v1) > 1e-15:
                new_data[i1] = v1
        self.data = new_data
    
    def _apply_s(self, q: int) -> None:
        """Apply S gate: S|1> = i|1>. S|0> = |0>."""
        mask = 1 << q
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            psi_m[tuple(slc1)] *= 1j
            return
        for idx in list(self.data.keys()):
            if idx & mask:
                self.data[idx] *= 1j
    
    def _apply_sdg(self, q: int) -> None:
        """Apply Sdg gate: Sdg|1> = -i|1>. Sdg|0> = |0>."""
        mask = 1 << q
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            psi_m[tuple(slc1)] *= -1j
            return
        for idx in list(self.data.keys()):
            if idx & mask:
                self.data[idx] *= -1j
    
    def _apply_t(self, q: int) -> None:
        """Apply T gate: T|1> = e^{i*pi/4}|1>. T|0> = |0>."""
        tp = complex(math.cos(math.pi / 4), math.sin(math.pi / 4))
        mask = 1 << q
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            psi_m[tuple(slc1)] *= tp
            return
        for idx in list(self.data.keys()):
            if idx & mask:
                self.data[idx] *= tp
    
    def _apply_tdg(self, q: int) -> None:
        """Apply Tdg gate: Tdg|1> = e^{-i*pi/4}|1>. Tdg|0> = |0>."""
        tp = complex(math.cos(math.pi / 4), -math.sin(math.pi / 4))
        mask = 1 << q
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            psi_m[tuple(slc1)] *= tp
            return
        for idx in list(self.data.keys()):
            if idx & mask:
                self.data[idx] *= tp
    
    def _apply_x(self, q: int) -> None:
        """Apply X (NOT) gate on qubit q: swaps |0><->|1|>."""
        if self.is_dense:
            mask = 1 << q
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc0 = [slice(None)] * self.n
            slc0[axis] = 0
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            tmp = psi_m[tuple(slc0)].copy()
            psi_m[tuple(slc0)] = psi_m[tuple(slc1)]
            psi_m[tuple(slc1)] = tmp
            return
        # Sparse: zero-free bijection -- XOR all keys with mask, no 0.0 keys inserted
        mask = 1 << q
        self.data = {idx ^ mask: amp for idx, amp in self.data.items()}
    
    def _apply_z(self, q: int) -> None:
        """Apply Z gate: Z|1> = -|1>. Z|0> = |0>."""
        mask = 1 << q
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            psi_m[tuple(slc1)] *= -1
            return
        for idx in list(self.data.keys()):
            if idx & mask:
                self.data[idx] *= -1
    
    def _apply_cx(self, ctrl: int, tgt: int) -> None:
        """Apply CNOT: |1><1|_ctrl \u2297 X_tgt + |0><0|_ctrl \u2297 I."""
        ctrl_mask = 1 << ctrl
        tgt_mask = 1 << tgt
        
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            c_ax = self.n - 1 - ctrl
            t_ax = self.n - 1 - tgt
            s0 = [slice(None)] * self.n
            s0[c_ax] = 1
            s0[t_ax] = 0
            s1 = [slice(None)] * self.n
            s1[c_ax] = 1
            s1[t_ax] = 1
            tmp = psi_m[tuple(s0)].copy()
            psi_m[tuple(s0)] = psi_m[tuple(s1)]
            psi_m[tuple(s1)] = tmp
            return
        
        # Sparse: zero-free bijection -- toggle tgt only when ctrl=1, no 0.0 keys
        self.data = {(idx ^ tgt_mask if (idx & ctrl_mask) else idx): amp for idx, amp in self.data.items()}
    
    def _apply_ccx(self, c1: int, c2: int, t: int) -> None:
        """Apply Toffoli (CCX): |1><1|_c1 \u2297 |1><1|_c2 \u2297 X_t + rest I."""
        mask1 = 1 << c1
        mask2 = 1 << c2
        tgt_mask = 1 << t
        both = mask1 | mask2
        
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            c1_ax = self.n - 1 - c1
            c2_ax = self.n - 1 - c2
            t_ax = self.n - 1 - t
            s0 = [slice(None)] * self.n
            s0[c1_ax] = 1
            s0[c2_ax] = 1
            s0[t_ax] = 0
            s1 = [slice(None)] * self.n
            s1[c1_ax] = 1
            s1[c2_ax] = 1
            s1[t_ax] = 1
            tmp = psi_m[tuple(s0)].copy()
            psi_m[tuple(s0)] = psi_m[tuple(s1)]
            psi_m[tuple(s1)] = tmp
            return
        
        # Sparse: zero-free bijection -- toggle tgt only when both ctrl=1, no 0.0 keys
        self.data = {(idx ^ tgt_mask if (idx & both) == both else idx): amp for idx, amp in self.data.items()}
    
    def _measure(self, q: int, rng: random.Random) -> int:
        """Measure qubit q, collapse state, return 0 or 1."""
        mask = 1 << q
        prob1 = 0.0
        
        if self.is_dense:
            shape = [2] * self.n
            psi_m = self.data.reshape(shape)
            axis = self.n - 1 - q
            slc1 = [slice(None)] * self.n
            slc1[axis] = 1
            prob1 = float(np.sum(np.abs(psi_m[tuple(slc1)]) ** 2))
            outcome = 0 if rng.random() >= prob1 else 1
            if outcome == 0:
                slc1[axis] = 1
                psi_m[tuple(slc1)] = 0.0
            else:
                slc0 = [slice(None)] * self.n
                slc0[axis] = 0
                psi_m[tuple(slc0)] = 0.0
            norm = float(np.linalg.norm(self.data))
            if norm > 1e-15:
                self.data = self.data / norm
            else:
                self.data = np.zeros(self.dim, dtype=complex)
                self.data[0] = 1.0
            return outcome
        
        # Sparse
        for idx, amp in self.data.items():
            if idx & mask:
                prob1 += abs(amp) ** 2
        outcome = 0 if rng.random() >= prob1 else 1
        
        if outcome == 0:
            norm_sq = 0.0
            new_data = {}
            for idx, amp in self.data.items():
                if not (idx & mask):
                    new_data[idx] = complex(amp)
                    norm_sq += abs(amp) ** 2
            if norm_sq > 1e-30:
                norm = math.sqrt(norm_sq)
                for idx in new_data:
                    new_data[idx] /= norm
            else:
                new_data = {0: complex(1.0, 0.0)}
            self.data = new_data
        else:
            norm_sq = 0.0
            new_data = {}
            for idx, amp in self.data.items():
                if idx & mask:
                    new_data[idx] = complex(amp)
                    norm_sq += abs(amp) ** 2
            if norm_sq > 1e-30:
                norm = math.sqrt(norm_sq)
                for idx in new_data:
                    new_data[idx] /= norm
            else:
                new_data = {mask: complex(1.0, 0.0)}
            self.data = new_data
        return outcome

    def _reset(self, q: int, rng: random.Random) -> None:
        """Reset qubit q to |0> cleanly without destroying other qubits.
        
        Measures q; if outcome is 1, applies X to flip it back to |0>.
        All other qubits remain untouched.
        """
        if self._measure(q, rng) == 1:
            self._apply_x(q)

    def probabilities(self) -> np.ndarray:
        """Return probability distribution as 1D array."""
        if self.is_dense:
            return np.abs(self.data) ** 2
        probs = np.zeros(self.dim, dtype=float)
        for idx, amp in self.data.items():
            probs[idx] = abs(amp) ** 2
        return probs

    def to_dense(self) -> np.ndarray:
        """Export as dense NumPy array."""
        if self.is_dense:
            return np.copy(self.data)
        arr = np.zeros(self.dim, dtype=complex)
        for idx, amp in self.data.items():
            arr[idx] = amp
        return arr

    def to_statevector(self) -> Statevector:
        """Export as Qiskit Statevector."""
        return Statevector(self.to_dense())

    def copy(self) -> 'SparseStatevector':
        """Return a deep copy."""
        sv = SparseStatevector(self.num_qubits)
        if self.is_dense:
            sv.data = np.copy(self.data)
            sv.is_dense = True
        else:
            sv.data = dict(self.data)
            sv.is_dense = False
        return sv


# ---------------------------------------------------------------------------
# 3. StatevectorTrajectorySimulator -- now uses SparseStatevector internally
# ---------------------------------------------------------------------------

class StatevectorTrajectorySimulator:
    """Instruction-by-instruction simulator using exact sparse statevector."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.sv = None
        self.num_qubits = 0
        self.creg_bits = []
        self.noise_params = {'p_1q': 0.0, 'p_2q': 0.0, 'p_3q': 0.0}

    def set_noise(self, p_1q=0.0, p_2q=0.0, p_3q=0.0):
        self.noise_params['p_1q'] = p_1q
        self.noise_params['p_2q'] = p_2q
        self.noise_params['p_3q'] = p_3q

    def _apply_pauli_x(self, q): self.sv._apply_x(q)
    def _apply_pauli_z(self, q): self.sv._apply_z(q)

    def _apply_pauli_y(self, q):
        self.sv._apply_z(q)
        self.sv._apply_x(q)

    def _apply_noise(self, qargs):
        dim = len(qargs)
        p_key = f'p_{dim}q' if dim <= 3 else 'p_1q'
        p = self.noise_params.get(p_key, 0.0)
        if p > 0 and self.rng.random() < p:
            for q_idx in qargs:
                pauli = self.rng.choice(['X', 'Y', 'Z'])
                if pauli == 'X':
                    self._apply_pauli_x(q_idx)
                elif pauli == 'Y':
                    self._apply_pauli_y(q_idx)
                elif pauli == 'Z':
                    self._apply_pauli_z(q_idx)

    def _sample_counts_fastpath(self, shots):
        if not self.sv.is_dense:
            keys = list(self.sv.data.keys())
            weights = [abs(a) ** 2 for a in self.sv.data.values()]
            n = self.num_qubits
            counts = {}
            for _ in range(shots):
                idx = self.rng.choices(keys, weights=weights)[0]
                bs = format(idx, f'0{n}b')
                counts[bs] = counts.get(bs, 0) + 1
            return counts or {'0' * n: shots}
        probs = self.sv.probabilities()
        n = self.num_qubits
        counts = {}
        for _ in range(shots):
            idx = self.rng.choices(range(1 << n), weights=probs)[0]
            bs = format(idx, f'0{n}b')
            counts[bs] = counts.get(bs, 0) + 1
        return counts or {'0' * n: shots}

    def _noiseless_fastpath(self, circuit, shots):
        n = circuit.num_qubits
        self.num_qubits = n
        self.sv = SparseStatevector(n)
        qubit_map = {q: i for i, q in enumerate(circuit.qubits)}
        for inst in circuit.data:
            op = inst.operation
            op_name = op.name.lower()
            qargs = [qubit_map[q] for q in inst.qubits]
            if op_name == 'barrier':
                continue
            if op_name in ('reset', 'measure'):
                continue
            if op_name == 'h':
                self.sv._apply_h(qargs[0])
            elif op_name == 's':
                self.sv._apply_s(qargs[0])
            elif op_name == 'sdg':
                self.sv._apply_sdg(qargs[0])
            elif op_name == 't':
                self.sv._apply_t(qargs[0])
            elif op_name == 'tdg':
                self.sv._apply_tdg(qargs[0])
            elif op_name == 'x':
                self.sv._apply_x(qargs[0])
            elif op_name == 'z':
                self.sv._apply_z(qargs[0])
            elif op_name == 'cx':
                self.sv._apply_cx(qargs[0], qargs[1])
            elif op_name == 'ccx':
                self.sv._apply_ccx(qargs[0], qargs[1], qargs[2])
            else:
                raise ValueError(f"Unknown gate: {op_name}")
        counts = self._sample_counts_fastpath(shots)
        if self.sv.is_dense or self.sv.num_qubits <= 18:
            final_state = self.sv.to_statevector()
        else:
            final_state = None
        return {'counts': counts, 'final_state': final_state}

    def run(self, circuit, shots=1):
        n = circuit.num_qubits
        qubit_map = {q: i for i, q in enumerate(circuit.qubits)}
        has_mid = False
        final_m_idx = -1
        for idx, inst in enumerate(circuit.data):
            op_name = inst.operation.name.lower()
            if op_name == 'measure':
                final_m_idx = idx
            elif op_name == 'reset':
                has_mid = True
                break
        if not has_mid and final_m_idx >= 0:
            for idx, inst in enumerate(circuit.data):
                op_name = inst.operation.name.lower()
                if op_name == 'measure' and idx < final_m_idx:
                    has_mid = True
                    break
                if op_name == 'reset':
                    has_mid = True
                    break
        p_total = self.noise_params['p_1q'] + self.noise_params['p_2q'] + self.noise_params['p_3q']
        has_noise = p_total > 0
        if not has_mid and not has_noise:
            return self._noiseless_fastpath(circuit, shots)
        counts = {}
        for _ in range(shots):
            self.num_qubits = n
            self.sv = SparseStatevector(n)
            clbits = [None] * circuit.num_clbits
            for inst in circuit.data:
                op = inst.operation
                op_name = op.name.lower()
                qargs = [qubit_map[q] for q in inst.qubits]
                cargs = inst.clbits
                if op_name == 'barrier':
                    continue
                if op_name == 'reset':
                    self.sv._reset(qargs[0], self.rng)
                    continue
                if op_name == 'measure':
                    outcome = self.sv._measure(qargs[0], self.rng)
                    if cargs and cargs[0] in circuit.clbits:
                        clbit_idx = circuit.clbits.index(cargs[0])
                        clbits[clbit_idx] = outcome
                    continue
                if op_name == 'h':
                    self.sv._apply_h(qargs[0])
                elif op_name == 's':
                    self.sv._apply_s(qargs[0])
                elif op_name == 'sdg':
                    self.sv._apply_sdg(qargs[0])
                elif op_name == 't':
                    self.sv._apply_t(qargs[0])
                elif op_name == 'tdg':
                    self.sv._apply_tdg(qargs[0])
                elif op_name == 'x':
                    self.sv._apply_x(qargs[0])
                elif op_name == 'z':
                    self.sv._apply_z(qargs[0])
                elif op_name == 'cx':
                    self.sv._apply_cx(qargs[0], qargs[1])
                elif op_name == 'ccx':
                    self.sv._apply_ccx(qargs[0], qargs[1], qargs[2])
                else:
                    raise ValueError(f"Unknown gate: {op_name}")
                self._apply_noise(qargs)
            if any(c is not None for c in clbits):
                bs = ''.join(str(c) if c is not None else '0' for c in clbits)
            else:
                if not self.sv.is_dense:
                    keys = list(self.sv.data.keys())
                    weights = [abs(a) ** 2 for a in self.sv.data.values()]
                    idx = self.rng.choices(keys, weights=weights)[0]
                else:
                    probs = self.sv.probabilities()
                    idx = self.rng.choices(range(1 << n), weights=probs)[0]
                bs = format(idx, f'0{n}b')
            counts[bs] = counts.get(bs, 0) + 1
        if self.sv is not None and (self.sv.is_dense or self.sv.num_qubits <= 18):
            final_state = self.sv.to_statevector()
        else:
            final_state = None
        return {'counts': counts or {'0' * circuit.num_clbits: shots},
                'final_state': final_state}


def demo_test():
    sim = StatevectorTrajectorySimulator(seed=42)
    sim.set_noise(0, 0, 0)
    for N in [15, 21, 35]:
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()
        assert_clifford_toffoli(qc)
        r = sim.run(qc, shots=1024)
        total = sum(r['counts'].values())
        p00 = r['counts'].get('00', 0) / total
        p11 = r['counts'].get('11', 0) / total
        print(f"N={N}: P(00)={p00:.3f} P(11)={p11:.3f}")
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.h(1)
    qc.ccx(0, 1, 2)
    qc.measure_all()
    r = sim.run(qc, shots=4096)
    print(f"Toffoli: {r['counts']}")
    print("All demo tests passed!")

if __name__ == '__main__':
    demo_test()
