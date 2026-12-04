#!/usr/bin/env python3
"""ibm_hardware_validation.py — Part 4: Live IBM Quantum QPU Validation

Builds 3 compact Clifford+Toffoli circuits, transpiles for ibm_marrakesh,
submits to real QPU via SamplerV2, extracts raw phase counts,
and feeds them into regev_lattice_solver.py for exact factor recovery.

SECURITY: Reads IBM_QUANTUM_API_KEY and IBM_QUANTUM_CRN from os.environ.
           NEVER prints/logs/saves these secrets!
"""

import json
import math
import os
import sys
import time
from typing import List, Tuple, Optional, Dict, Any

import numpy as np

# Security: read env vars (NEVER print/log these!)
API_KEY = os.environ.get("IBM_QUANTUM_API_KEY", "")
CRN = os.environ.get("IBM_QUANTUM_CRN", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from regev_lattice_solver import (
    compute_short_relation_vector,
    recover_factors,
    lll_reduce,
    bkz_reduce,
    build_dual_lattice_from_phases,
)
from regev_streaming_engine import generate_regev_instance, build_streaming_iqpe_circuit


# =====================================================================
# 1. Build regev_n15_streaming_iqpe — explicit U_4^1 = CSWAP(y0,y2) CSWAP(y1,y3)
# =====================================================================

def build_regev_n15_streaming_iqpe() -> QuantumCircuit:
    """Build compact N=15 2D Streaming Regev IQPE circuit.
    
    d=2, B=3, 1 recycled ctrl + 4-qubit y_reg initialized |1>.
    U_4^1: controlled *4 mod 15 = CSWAP(y0,y2) + CSWAP(y1,y3).
    U_4^2 = I, U_4^4 = I, U_1^* = I.
    Semi-classical phase feedback via if_test: if prev_bit == 1: sdg/tdg(ctrl).
    """
    n_control = 1
    n_y = 4  # N=15 needs 4 qubits
    
    ctrl_q = QuantumRegister(n_control, "ctrl")
    y_q = QuantumRegister(n_y, "y")
    cl_reg = ClassicalRegister(6, "result")  # d=2, B=3
    
    qc = QuantumCircuit(ctrl_q, y_q, cl_reg)
    
    # Initialize y_reg to |1>
    qc.x(y_q[0])
    
    def apply_cswap(qc, ctrl, a, b):
        """Controlled SWAP: swap |ab> when ctrl=1 using {cx, ccx}."""
        qc.ccx(ctrl, b, a)
        qc.cx(a, b)
        qc.ccx(ctrl, b, a)
        qc.cx(a, b)
        qc.ccx(ctrl, b, a)
    
    # 6 stages: dim 0 bits [MSB->LSB], dim 1 bits [MSB->LSB]
    # b = [4, 1] for N=15, a = [2, 4] with standard instance
    # b_0 = 4, b_1 = 1
    # For b=4: 4^4 mod 15 = 1? 4^2=16=1, 4^4=1, so U^4 = I
    # 4^2 mod 15 = 1 -> U^2 = I
    # 4^1 mod 15 = 4 -> U_4^1 = CSWAP(y0,y2) + CSWAP(y1,y3) as above
    # For b=1: all powers = 1 -> U^* = I (no-op)
    
    def stage(dim_idx, bit_pos, cl_bit):
        """Single IQPE stage: H, ctrl-U, feedback, H, measure, reset."""
        qc.h(ctrl_q[0])
        
        if dim_idx == 0:
            power_exp = 1 << (2 - bit_pos)  # B=3: powers 4, 2, 1
            b_val = 4
            b_power = pow(b_val, power_exp, 15)
            if b_power == 4:
                # Apply U_4^1 = CSWAP(y0,y2) + CSWAP(y1,y3)
                apply_cswap(qc, ctrl_q[0], y_q[0], y_q[2])
                apply_cswap(qc, ctrl_q[0], y_q[1], y_q[3])
            # b_power == 1: identity, do nothing
        # dim_idx == 1: b=1, all powers = 1, identity always
        
        # Semi-classical feedback: loop over ALL previously measured bits in this dimension
        for prev_bit_in_dim in range(bit_pos):
            prev_stage_idx = dim_idx * 3 + prev_bit_in_dim
            k = bit_pos - prev_bit_in_dim
            if k == 1:
                with qc.if_test((cl_reg[prev_stage_idx], 1)):
                    qc.sdg(ctrl_q[0])
            elif k == 2:
                with qc.if_test((cl_reg[prev_stage_idx], 1)):
                    qc.tdg(ctrl_q[0])
        
        qc.h(ctrl_q[0])
        qc.measure(ctrl_q[0], cl_reg[cl_bit])
        qc.reset(ctrl_q[0])
    
    cl_bit = 0
    for dim_idx in range(2):
        for bit_pos in range(3):
            stage(dim_idx, bit_pos, cl_bit)
            cl_bit += 1
    
    return qc


# =====================================================================
# 2. Build rns_mod3_period_kernel — Compact RNS mod 3 period finding
# =====================================================================

def build_rns_mod3_period_kernel() -> QuantumCircuit:
    """RNS residue mod 3 period-finding Kitaev IQPE.
    
    1 recycled ctrl + 2-qubit y_mod3 for 2 mod 3, order 2.
    U_2: controlled-SWAP on y0, y1 via {cx, ccx}.
    Measuring phase 0.5 for order 2.
    """
    ctrl_q = QuantumRegister(1, "ctrl")
    y_q = QuantumRegister(2, "y_mod3")
    cl_reg = ClassicalRegister(2, "result")
    
    qc = QuantumCircuit(ctrl_q, y_q, cl_reg)
    
    # Initialize y to |1>
    qc.x(y_q[0])
    
    def apply_ctrl_swap(qc, ctrl, a, b):
        qc.ccx(ctrl, b, a)
        qc.cx(a, b)
        qc.ccx(ctrl, b, a)
        qc.cx(a, b)
        qc.ccx(ctrl, b, a)
    
    # Stage 0: H, U (controlled-SWAP), H, measure, reset
    qc.h(ctrl_q[0])
    apply_ctrl_swap(qc, ctrl_q[0], y_q[0], y_q[1])
    qc.h(ctrl_q[0])
    qc.measure(ctrl_q[0], cl_reg[0])
    qc.reset(ctrl_q[0])
    
    # Stage 1: H with if_test feedback, U, H, measure
    qc.h(ctrl_q[0])
    with qc.if_test((cl_reg[0], 1)):
        qc.sdg(ctrl_q[0])
    apply_ctrl_swap(qc, ctrl_q[0], y_q[0], y_q[1])
    qc.h(ctrl_q[0])
    qc.measure(ctrl_q[0], cl_reg[1])
    qc.reset(ctrl_q[0])
    
    return qc


# =====================================================================
# 3. Build bell_calibration_anchor
# =====================================================================

def build_bell_calibration_anchor() -> QuantumCircuit:
    """2-qubit Bell circuit for live QPU readout/entanglement baseline."""
    qr = QuantumRegister(2, "q")
    cr = ClassicalRegister(2, "c")
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc


# =====================================================================
# 4. Main: Connect to IBM Cloud, submit, extract, feed solver
# =====================================================================

def main() -> Dict[str, Any]:
    """Full IBM Quantum QPU validation pipeline."""
    
    if not API_KEY or not CRN:
        print("ERROR: IBM_QUANTUM_API_KEY or IBM_QUANTUM_CRN not set in environment.")
        print("Set: export IBM_QUANTUM_API_KEY='your_key'")
        print("Set: export IBM_QUANTUM_CRN='your_crn'")
        sys.exit(1)
    
    # Step 1: Connect to IBM Cloud
    print("=" * 70)
    print("IBM QUANTUM QPU VALIDATION — PART 4")
    print("=" * 70)
    print(f"\nConnecting to IBM Cloud...")
    
    service = QiskitRuntimeService(
        channel="ibm_cloud",
        token=API_KEY,
        instance=CRN,
    )
    
    # Step 2: Pick backend — prefer ibm_marrakesh
    print("\nListing available backends...")
    backends = service.backends()
    print(f"  Found {len(backends)} backends:")
    
    target_backend = None
    for b in backends:
        name = b.name
        status = b.status()
        nq = b.num_qubits
        pending = status.pending_jobs
        operational = status.operational
        print(f"  {name}: {nq} qubits, pending={pending}, operational={operational}")
        if "marrakesh" in name and operational:
            target_backend = b
            print(f"  -> SELECTED: {name}")
    
    if target_backend is None:
        print("\nibm_marrakesh not found or not operational. Choosing least-busy >=10 qubits...")
        target_backend = service.least_busy(simulator=False, min_num_qubits=10)
        print(f"  -> SELECTED: {target_backend.name}")
    
    backend = target_backend
    
    # Record public backend specs (NO secrets!)
    backend_specs = {
        "name": backend.name,
        "num_qubits": backend.num_qubits,
        "pending_jobs": backend.status().pending_jobs,
        "operational": backend.status().operational,
        "basis_gates": getattr(backend, "basis_gates", None) or (
            list(backend.target.operation_names) if hasattr(backend, "target") else []
        ),
    }
    
    # Try to get 2Q median error
    try:
        props = backend.properties()
        cx_errors = []
        for g in props.gates:
            if g.gate == "cx":
                for p in g.parameters:
                    if p.name == "gate_error":
                        cx_errors.append(p.value)
        if cx_errors:
            backend_specs["median_2q_error"] = float(np.median(cx_errors))
    except Exception:
        try:
            target_props = backend.target
            if hasattr(target_props, "gate_errors"):
                errs = [e for e in target_props.gate_errors.values() if e > 0]
                if errs:
                    backend_specs["median_2q_error"] = float(np.median(list(errs)))
        except Exception:
            pass
    
    print(f"\nBackend specs: {json.dumps(backend_specs, indent=2)}")
    
    # Step 3: Build 3 compact circuits
    print("\n" + "-" * 50)
    print("Building 3 compact circuits...")
    
    qc_n15 = build_regev_n15_streaming_iqpe()
    print(f"  regev_n15_streaming_iqpe: {qc_n15.num_qubits} qubits")
    
    qc_rns = build_rns_mod3_period_kernel()
    print(f"  rns_mod3_period_kernel: {qc_rns.num_qubits} qubits")
    
    qc_bell = build_bell_calibration_anchor()
    print(f"  bell_calibration_anchor: {qc_bell.num_qubits} qubits")
    
    # Verify no UnitaryGate
    for name, qc in [("regev_n15", qc_n15), ("rns_mod3", qc_rns), ("bell", qc_bell)]:
        for inst in qc.data:
            op_name = inst.operation.name
            if op_name == "UnitaryGate":
                raise ValueError(f"{name}: UnitaryGate found!")
    print("  -> All circuits verified: ZERO UnitaryGate")
    
    # Step 4: Transpile all 3 + full Barenco V-chain (ISA metrics only)
    print("\n" + "-" * 50)
    print("Transpiling circuits...")
    
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    
    circuits = {}
    isa_metrics = {}
    
    for name, qc_in in [("regev_n15", qc_n15), ("rns_mod3", qc_rns), ("bell", qc_bell)]:
        isa_qc = pm.run(qc_in)
        circuits[name] = isa_qc
        ops = {}
        for inst in isa_qc.data:
            op_name = inst.operation.name
            ops[op_name] = ops.get(op_name, 0) + 1
        depth = isa_qc.depth()
        isa_metrics[name] = {
            "isa_depth": depth,
            "isa_ops": ops,
            "num_qubits_isa": isa_qc.num_qubits,
        }
        print(f"  {name}: depth={depth}, ops={ops}")
    
    # Also transpile the full Barenco V-chain circuit (ISA metrics only, NO submission!)
    print("\n  Transpiling full Barenco V-chain N=15 circuit (ISA metrics only)...")
    try:
        instance_n15 = generate_regev_instance(15, 42)
        full_qc_n15, _, _ = build_streaming_iqpe_circuit(instance_n15, B=3)
        isa_full = pm.run(full_qc_n15)
        full_ops = {}
        for inst in isa_full.data:
            op_name = inst.operation.name
            full_ops[op_name] = full_ops.get(op_name, 0) + 1
        cz_count = full_ops.get("cz", 0) + full_ops.get("ecr", 0)
        isa_metrics["barenco_vchain_n15_full"] = {
            "isa_depth": isa_full.depth(),
            "isa_ops": full_ops,
            "cz_count": cz_count,
            "num_qubits_isa": isa_full.num_qubits,
        }
        print(f"    Full V-chain: depth={isa_full.depth()}, cz+ecr={cz_count}, ops={dict(sorted(full_ops.items()))}")
    except Exception as e:
        print(f"    ERROR transpiling full V-chain: {e}")
        isa_metrics["barenco_vchain_n15_full"] = {"error": str(e)}
    
    # Step 5: Submit ONE batched SamplerV2 job with 1024 shots
    print("\n" + "-" * 50)
    print("Submitting batched SamplerV2 job to QPU...")
    
    sampler = SamplerV2(mode=backend)
    
    job = sampler.run(
        [circuits["bell"], circuits["rns_mod3"], circuits["regev_n15"]],
        shots=1024,
    )
    print(f"  Job ID: {job.job_id()}")
    print("  Waiting for results (this may take a few minutes)...")
    
    result = job.result(timeout=300)
    print("  Job completed!")
    
    # Step 6: Extract raw hardware counts
    print("\n" + "-" * 50)
    print("Extracting raw hardware counts...")
    
    raw_counts = {}
    keys = ["bell", "rns_mod3", "regev_n15"]
    
    for idx, key in enumerate(keys):
        pub_result = result[idx]
        counts_data = pub_result.join_data().get_counts()
        raw_counts[key] = counts_data
        total_shots = sum(counts_data.values())
        print(f"  {key}: {len(counts_data)} outcomes, {total_shots} shots")
        sorted_counts = sorted(counts_data.items(), key=lambda x: -x[1])
        for bitstring, cnt in sorted_counts[:5]:
            print(f"    {bitstring}: {cnt}")
    
    # Step 7: Analyze regev_n15 counts for phase extraction
    print("\n" + "-" * 50)
    print("Phase extraction from regev_n15 hardware counts...")
    
    n15_counts = raw_counts["regev_n15"]
    
    # ISA circuit cregs layout
    isa_n15 = circuits["regev_n15"]
    print(f"  ISA circuit cregs: {isa_n15.cregs}")
    print(f"  ISA circuit qubits: {isa_n15.num_qubits}")
    
    # Map measurements to classical bits
    meas_bits = []
    for inst in isa_n15.data:
        if inst.operation.name == "measure":
            for carg in inst.clbits:
                meas_bits.append((carg._register.name, carg._index))
    print(f"  MEASURE ops (creg, idx): {meas_bits[:6]}")
    
    phase_samples = []
    for bs, cnt in n15_counts.items():
        clean = bs.replace(" ", "")
        if len(clean) < 6:
            continue
        clean = clean.zfill(6)[-6:]
        # Qiskit get_counts() is big-endian: clean[5 - j] corresponds to cl_reg[j]
        m = [int(clean[5 - j]) for j in range(6)]
        phi0 = (m[0] * 1 + m[1] * 2 + m[2] * 4) / 8.0
        phi1 = (m[3] * 1 + m[4] * 2 + m[5] * 4) / 8.0
        for _ in range(cnt):
            phase_samples.append([phi0, phi1])
    
    print(f"  Extracted {len(phase_samples)} phase samples from regev_n15")
    if phase_samples:
        phi0s = [s[0] for s in phase_samples]
        phi1s = [s[1] for s in phase_samples]
        print(f"  phi0 range: [{min(phi0s):.3f}, {max(phi0s):.3f}], mean={np.mean(phi0s):.3f}")
        print(f"  phi1 range: [{min(phi1s):.3f}, {max(phi1s):.3f}], mean={np.mean(phi1s):.3f}")
        
        from collections import Counter
        rounded = [("%.3f" % s[0], "%.3f" % s[1]) for s in phase_samples]
        peak = Counter(rounded).most_common(5)
        print(f"  Top phase pairs: {peak}")
    
    # Step 7b: Analyze RNS mod3 counts
    print("\n  RNS mod3 period kernel analysis:")
    rns_counts = raw_counts["rns_mod3"]
    rns_phase_vals = []
    for bs, cnt in rns_counts.items():
        clean = bs.replace(" ", "")
        if len(clean) >= 2:
            clean = clean.zfill(2)[-2:]
            m = [int(clean[1 - j]) for j in range(2)]
            phi = (m[0] * 1 + m[1] * 2) / 4.0
            for _ in range(cnt):
                rns_phase_vals.append(phi)
    if rns_phase_vals:
        from collections import Counter as Counter2
        phase_hist = Counter2(rns_phase_vals).most_common(5)
        print(f"    Phase histogram: {phase_hist}")
        peak_rns = phase_hist[0][0] if phase_hist else 0
        print(f"    Peak phase: {peak_rns:.3f} (expect 0.5 for mod 3 period 2)")
        rns_peak_good = abs(peak_rns - 0.5) < 0.2
        print(f"    RNS mod 3 match: {rns_peak_good}")
    else:
        rns_peak_good = False
        peak_rns = 0.0
    
    # Step 7c: Analyze bell counts
    print("\n  Bell calibration analysis:")
    bell_counts = raw_counts["bell"]
    bell_00 = bell_counts.get("00", 0)
    bell_11 = bell_counts.get("11", 0)
    total_bell = sum(bell_counts.values())
    bell_fidelity = (bell_00 + bell_11) / total_bell if total_bell > 0 else 0
    print(f"    P(00)={bell_00/total_bell:.3f}, P(11)={bell_11/total_bell:.3f}, fidelity={bell_fidelity:.3f}")
    
    # Step 8: Feed real hardware phase shots through regev_lattice_solver.py
    print("\n" + "-" * 50)
    print("Feeding regev_n15 hardware phases into regev_lattice_solver.py...")
    
    instance_n15 = generate_regev_instance(15, 42)
    N = instance_n15["N"]
    a_values = instance_n15["a_values"]
    b_values = instance_n15["b_values"]
    print(f"  N={N}, a={a_values}, b={b_values}")
    print(f"  Expected factors: {instance_n15['p']} * {instance_n15['q']} = {instance_n15['p'] * instance_n15['q']}")
    
    # Draw representative 32-shot subset from the 1024 hardware histogram for RANSAC+BKZ
    rng_sub = np.random.default_rng(42)
    if len(phase_samples) > 32:
        idx_sub = rng_sub.choice(len(phase_samples), size=32, replace=False)
        solver_samples = [phase_samples[int(i)] for i in idx_sub]
    else:
        solver_samples = phase_samples

    recovered_r = compute_short_relation_vector(
        solver_samples, N, b_values,
        use_ransac=True, use_bkz=True,
        n_ransac_iter=200, d=2, S=64,
        a_values=a_values,
    )
    
    print(f"\n  Recovered relation r = {recovered_r}")
    
    recovered_factors = None
    if recovered_r is not None:
        recovered_factors = recover_factors(recovered_r, a_values, N)
        print(f"  Recovered factors: {recovered_factors}")
    
    factor_success = False
    if recovered_factors is not None:
        p, q = recovered_factors
        factor_success = (p > 1 and q > 1 and p * q == N)
        print(f"  Factor recovery SUCCESS: {p} * {q} = {N} [VALID={factor_success}]")
    else:
        print("  Factor recovery FAILED: no valid relation found from hardware data")
    
    # LLL fallback
    if not factor_success and phase_samples:
        print("\n  Trying direct LLL fallback (no RANSAC)...")
        r2 = compute_short_relation_vector(
            phase_samples, N, b_values,
            use_ransac=False, use_bkz=False, d=2, S=64, a_values=a_values,
        )
        print(f"  LLL-only result: r={r2}")
        if r2 is not None:
            factors2 = recover_factors(r2, a_values, N)
            print(f"  LLL-only factors: {factors2}")
            if factors2 is not None:
                p, q = factors2
                factor_success = (p > 1 and q > 1 and p * q == N)
    
    # Report dict
    report = {
        "pipeline": "ibm_hardware_validation",
        "job_id": str(job.job_id()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": backend_specs,
        "circuits": {
            "regev_n15_streaming_iqpe": {
                "num_qubits": qc_n15.num_qubits,
                "num_clbits": qc_n15.num_clbits,
                "isa_metrics": isa_metrics.get("regev_n15", {}),
            },
            "rns_mod3_period_kernel": {
                "num_qubits": qc_rns.num_qubits,
                "num_clbits": qc_rns.num_clbits,
                "isa_metrics": isa_metrics.get("rns_mod3", {}),
            },
            "bell_calibration_anchor": {
                "num_qubits": qc_bell.num_qubits,
                "num_clbits": qc_bell.num_clbits,
                "isa_metrics": isa_metrics.get("bell", {}),
            },
        },
        "barenco_vchain_n15_full_metrics": isa_metrics.get("barenco_vchain_n15_full", {}),
        "hardware_counts_summary": {
            "regev_n15": {
                "total_shots": sum(n15_counts.values()),
                "num_outcomes": len(n15_counts),
                "top_outcomes": sorted(n15_counts.items(), key=lambda x: -x[1])[:8],
            },
            "rns_mod3": {
                "total_shots": sum(rns_counts.values()),
                "num_outcomes": len(rns_counts),
                "top_outcomes": sorted(rns_counts.items(), key=lambda x: -x[1])[:8],
                "peak_phase": float(peak_rns) if isinstance(peak_rns, float) else peak_rns,
                "mod3_match": rns_peak_good,
            },
            "bell": {
                "total_shots": sum(bell_counts.values()),
                "num_outcomes": len(bell_counts),
                "bell_fidelity": float(bell_fidelity),
            },
        },
        "phase_recovery": {
            "num_phase_samples": len(phase_samples),
            "phase_range_phi0": [float(np.min(phi0s)), float(np.max(phi0s))] if phase_samples else None,
            "phase_mean_phi0": float(np.mean(phi0s)) if phase_samples else None,
            "phase_mean_phi1": float(np.mean(phi1s)) if phase_samples else None,
            "top_rounded_phase_pairs": [(f"({p[0]}, {p[1]})", c) for p, c in peak] if phase_samples else [],
        },
        "regev_lattice_recovery": {
            "recovered_relation": recovered_r,
            "recovered_factors": list(recovered_factors) if recovered_factors else None,
            "factor_recovery_success": factor_success,
        },
    }
    
    # Write report to JSON
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "part4_ibm_hardware_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\n{'=' * 70}")
    print(f"REPORT SAVED: {report_path}")
    print(f"{'=' * 70}")
    
    return report


if __name__ == "__main__":
    main()