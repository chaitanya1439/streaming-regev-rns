#!/usr/bin/env python3
"""ibm_followup_validation.py — Distinct-Generator, Held-Out Split & Real-U^2 RNS Validation

Added --independent-d4-only: Submits ONLY regev_n15_distinct_d4 as a separate IBM job (4,096 shots),
evaluates out-of-sample orthogonality vs previously discovered r=[0,-1,0,-2] AND independent fresh
fpylll recovery from the new job's [0:2048) split. Saves to --out (default part9_ibm_independent_d4_report.json).
"""

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import XGate
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d46_fpylll_solver import build_dual_integer_matrix, solve_integer_basis_fpylll
from ibm_scaled_validation import (
    apply_cswap,
    bitstrings_to_phase_samples,
    bitstrings_unique_sorted,
    build_n15_scaled_streaming,
    check_mod_relation_n15,
)


def ctrl_mul_mod15_general(qc: QuantumCircuit, ctrl, y, a: int) -> None:
    if a == 1:
        return
    def mul2():
        apply_cswap(qc, ctrl, y[2], y[3])
        apply_cswap(qc, ctrl, y[1], y[2])
        apply_cswap(qc, ctrl, y[0], y[1])
    def mul4():
        apply_cswap(qc, ctrl, y[0], y[2])
        apply_cswap(qc, ctrl, y[1], y[3])
    def mul8():
        apply_cswap(qc, ctrl, y[0], y[1])
        apply_cswap(qc, ctrl, y[1], y[2])
        apply_cswap(qc, ctrl, y[2], y[3])
    def mul14():
        for b in range(4):
            qc.cx(ctrl, y[b])
    if a == 2:
        mul2()
    elif a == 4:
        mul4()
    elif a == 8:
        mul8()
    elif a == 14:
        mul14()
    elif a == 11:
        mul4()
        mul14()
    elif a == 13:
        mul2()
        mul14()
    elif a == 7:
        mul8()
        mul14()
    else:
        raise ValueError(f"Unsupported multiplier a={a} mod 15")


def ctrl_mul2_mod5_exact(qc: QuantumCircuit, ctrl, y, anc) -> None:
    qc.ccx(ctrl, y[0], y[1])
    qc.ccx(ctrl, y[1], y[0])
    qc.ccx(ctrl, y[0], anc)
    qc.ccx(anc, y[1], y[2])
    qc.ccx(ctrl, y[0], anc)
    qc.ccx(ctrl, y[2], y[0])
    qc.ccx(ctrl, y[2], y[1])
    qc.ccx(ctrl, y[0], anc)
    qc.ccx(anc, y[1], y[2])
    qc.ccx(ctrl, y[0], anc)


def build_bell_zz_and_xx() -> Tuple[QuantumCircuit, QuantumCircuit]:
    qr_z, cr_z = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc_z = QuantumCircuit(qr_z, cr_z, name="bell_zz_witness")
    qc_z.h(0)
    qc_z.cx(0, 1)
    qc_z.measure([0, 1], [0, 1])
    qr_x, cr_x = QuantumRegister(2, "q"), ClassicalRegister(2, "c")
    qc_x = QuantumCircuit(qr_x, cr_x, name="bell_xx_witness")
    qc_x.h(0)
    qc_x.cx(0, 1)
    qc_x.h(0)
    qc_x.h(1)
    qc_x.measure([0, 1], [0, 1])
    return qc_z, qc_x


def build_regev_distinct_d4() -> Tuple[QuantumCircuit, List[Tuple[int, int]]]:
    specs = [(2, 2), (4, 1), (11, 1), (13, 2)]
    ctrl = QuantumRegister(1, "ctrl")
    y = QuantumRegister(4, "y")
    cl = ClassicalRegister(6, "c")
    qc = QuantumCircuit(ctrl, y, cl, name="regev_n15_distinct_d4")
    qc.x(y[0])
    bit_pos = 0
    for idx, (a, b_cnt) in enumerate(specs):
        if b_cnt == 2:
            b_lsb, b_msb = bit_pos, bit_pos + 1
            bit_pos += 2
            qc.h(ctrl[0])
            ctrl_mul_mod15_general(qc, ctrl[0], y, (a * a) % 15)
            qc.h(ctrl[0])
            qc.measure(ctrl[0], cl[b_lsb])
            qc.reset(ctrl[0])
            qc.h(ctrl[0])
            ctrl_mul_mod15_general(qc, ctrl[0], y, a)
            with qc.if_test((cl[b_lsb], 1)):
                qc.sdg(ctrl[0])
            qc.h(ctrl[0])
            qc.measure(ctrl[0], cl[b_msb])
        else:
            b_msb = bit_pos
            bit_pos += 1
            qc.h(ctrl[0])
            ctrl_mul_mod15_general(qc, ctrl[0], y, a)
            qc.h(ctrl[0])
            qc.measure(ctrl[0], cl[b_msb])
        if idx < len(specs) - 1:
            qc.reset(ctrl[0])
    return qc, specs


def build_rns_3ch_true_u2_u1() -> QuantumCircuit:
    c = QuantumRegister(3, "ctrl")
    y3 = QuantumRegister(2, "y3")
    y5 = QuantumRegister(3, "y5")
    anc5 = QuantumRegister(1, "anc5")
    y7 = QuantumRegister(3, "y7")
    cl = ClassicalRegister(6, "rns")
    qc = QuantumCircuit(c, y3, y5, anc5, y7, cl, name="rns_3ch_true_u2_u1")
    qc.x(y3[0])
    qc.x(y5[0])
    qc.x(y7[0])
    for i in range(3):
        qc.h(c[i])
    apply_cswap(qc, c[0], y3[0], y3[1])
    apply_cswap(qc, c[0], y3[0], y3[1])
    apply_cswap(qc, c[1], y5[0], y5[2])
    apply_cswap(qc, c[2], y7[0], y7[1])
    apply_cswap(qc, c[2], y7[1], y7[2])
    for i in range(3):
        qc.h(c[i])
        qc.measure(c[i], cl[2 * i])
        qc.reset(c[i])
    for i in range(3):
        qc.h(c[i])
    apply_cswap(qc, c[0], y3[0], y3[1])
    ctrl_mul2_mod5_exact(qc, c[1], y5, anc5[0])
    apply_cswap(qc, c[2], y7[1], y7[2])
    apply_cswap(qc, c[2], y7[0], y7[1])
    with qc.if_test((cl[0], 1)):
        qc.sdg(c[0])
    with qc.if_test((cl[2], 1)):
        qc.sdg(c[1])
    with qc.if_test((cl[4], 1)):
        qc.sdg(c[2])
    for i in range(3):
        qc.h(c[i])
        qc.measure(c[i], cl[2 * i + 1])
    return qc


def simulate_dynamic_iftest(qc: QuantumCircuit, shots: int = 256) -> Tuple[Dict[str, int], List[str]]:
    counts: Dict[str, int] = {}
    bitstrings: List[str] = []
    qindex = {q: i for i, q in enumerate(qc.qubits)}
    cindex = {c: i for i, c in enumerate(qc.clbits)}
    n_cl = len(qc.clbits)
    for _ in range(shots):
        sv = Statevector.from_int(0, 2 ** qc.num_qubits)
        cl = [0] * n_cl
        for inst in qc.data:
            nm = inst.operation.name
            if nm == "if_else":
                cond_bit, cond_val = inst.operation.condition
                branch = inst.operation.blocks[0] if cl[cindex[cond_bit]] == cond_val else None
                if branch is not None:
                    qmap = {bq: inst.qubits[idx] for idx, bq in enumerate(branch.qubits)}
                    for sub in branch.data:
                        sq = [qindex[qmap[q]] for q in sub.qubits]
                        sv = sv.evolve(sub.operation, sq)
            elif nm == "measure":
                sq = [qindex[q] for q in inst.qubits]
                out, sv = sv.measure(sq)
                for cb, ch in zip(inst.clbits, reversed(out)):
                    cl[cindex[cb]] = int(ch)
            elif nm == "reset":
                sq = [qindex[q] for q in inst.qubits]
                out, sv = sv.measure(sq)
                if out == "1":
                    sv = sv.evolve(XGate(), sq)
            elif nm != "barrier":
                sv = sv.evolve(inst.operation, [qindex[q] for q in inst.qubits])
        bs = "".join(str(cl[i]) for i in range(n_cl - 1, -1, -1))
        counts[bs] = counts.get(bs, 0) + 1
        bitstrings.append(bs)
    return counts, bitstrings


def bitstring_to_distinct_d4_phase(bs: str) -> List[float]:
    bits = [int(bs[5 - k]) for k in range(6)]
    return [0.25 * bits[0] + 0.5 * bits[1], 0.5 * bits[2], 0.5 * bits[3], 0.25 * bits[4] + 0.5 * bits[5]]


def binomial_z_score(k: int, n: int, p0: float = 0.5) -> float:
    sd = math.sqrt(n * p0 * (1.0 - p0))
    return round((k - n * p0) / sd, 2) if sd > 0 else 0.0


def analyze_distinct_d4_holdout(shot_list: List[str], known_relation: List[int] = None) -> Dict[str, Any]:
    gens = [2, 4, 11, 13]
    mid = len(shot_list) // 2
    train_shots, heldout_shots = shot_list[:mid], shot_list[mid:]
    train_counts = dict(Counter(train_shots))
    train_all = [bitstring_to_distinct_d4_phase(bs) for bs in train_shots]
    train_uniq = [bitstring_to_distinct_d4_phase(bs) for bs, _ in sorted(train_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    sub = train_uniq[: min(len(train_uniq), 8)] if len(train_uniq) >= 8 else (train_uniq + train_all)[:8]
    mat = build_dual_integer_matrix(sub, 64, 4)
    res = solve_integer_basis_fpylll(mat, 4, samples_for_scoring=train_all, block_size=12)
    recovered = []
    factors = [0, 0]
    for c in (res.get("candidates") or []):
        ok, pq = check_mod_relation_n15(c, gens)
        if ok and pq != (0, 0):
            recovered = c
            factors = list(pq)
            break
    ho_ok = 0
    if recovered:
        for bs in heldout_shots:
            phi = bitstring_to_distinct_d4_phase(bs)
            dot = sum(rj * phij for rj, phij in zip(recovered, phi))
            if abs(dot - round(dot)) < 1e-6:
                ho_ok += 1
    prev_r_ortho = 0
    if known_relation is not None and len(known_relation) == 4:
        for bs in shot_list:
            phi = bitstring_to_distinct_d4_phase(bs)
            dot = sum(rj * phij for rj, phij in zip(known_relation, phi))
            if abs(dot - round(dot)) < 1e-6:
                prev_r_ortho += 1
    result = {
        "generators": gens,
        "train_shots": len(train_shots),
        "heldout_shots": len(heldout_shots),
        "fpylll_recovered_on_train": recovered,
        "recovered_factors_n15": factors,
        "heldout_orthogonal_shots": ho_ok,
        "heldout_orthogonal_rate": round(ho_ok / max(1, len(heldout_shots)), 4),
        "heldout_z_vs_50pct": binomial_z_score(ho_ok, len(heldout_shots), 0.5),
        "train_counts": train_counts,
        "heldout_counts": dict(Counter(heldout_shots)),
    }
    if known_relation is not None:
        result["prev_relation"] = known_relation
        result["prev_relation_orthogonal_shots_total"] = prev_r_ortho
        result["prev_relation_orthogonal_rate"] = round(prev_r_ortho / max(1, len(shot_list)), 4)
        result["prev_relation_z_vs_50pct"] = binomial_z_score(prev_r_ortho, len(shot_list), 0.5)
    return result


def analyze_d8_holdout(shot_list: List[str]) -> Dict[str, Any]:
    _, gens8 = build_n15_scaled_streaming(8)
    mid = len(shot_list) // 2
    train_shots, heldout_shots = shot_list[:mid], shot_list[mid:]
    train_counts = dict(Counter(train_shots))
    train_all = bitstrings_to_phase_samples(train_counts, 8, max_samples=0)
    train_uniq = bitstrings_unique_sorted(train_counts, 8)
    sub = train_uniq[: min(len(train_uniq), 20)]
    mat = build_dual_integer_matrix(sub, 64, 8)
    res = solve_integer_basis_fpylll(mat, 8, samples_for_scoring=train_all, block_size=20)
    recovered = []
    factors = [0, 0]
    for c in (res.get("candidates") or []):
        ok, pq = check_mod_relation_n15(c, gens8)
        if ok and pq != (0, 0):
            recovered = c
            factors = list(pq)
            break
    ho_ortho = 0
    if recovered:
        for bs in heldout_shots:
            bits = [int(bs[7 - j]) for j in range(8)]
            dot2 = sum(recovered[j] * bits[j] for j in range(8)) % 2
            if dot2 == 0:
                ho_ortho += 1
    ho_parity = sum(1 for bs in heldout_shots
                    if (int(bs[7]) ^ int(bs[6]) ^ int(bs[5])) == 0
                    and (int(bs[4]) ^ int(bs[3]) ^ int(bs[2])) == 0)
    return {
        "generators": gens8,
        "train_shots": len(train_shots),
        "heldout_shots": len(heldout_shots),
        "fpylll_recovered_on_train": recovered,
        "recovered_factors_n15": factors,
        "heldout_orthogonal_shots": ho_ortho,
        "heldout_orthogonal_rate": round(ho_ortho / max(1, len(heldout_shots)), 4),
        "heldout_z_vs_50pct": binomial_z_score(ho_ortho, len(heldout_shots), 0.5),
        "heldout_joint_parity_shots": ho_parity,
        "heldout_joint_parity_rate": round(ho_parity / max(1, len(heldout_shots)), 4),
    }


def bhattacharyya_fidelity(p_cnt: Dict[str, int], q_cnt: Dict[str, int]) -> float:
    tp, tq = max(1, sum(p_cnt.values())), max(1, sum(q_cnt.values()))
    keys = set(p_cnt) | set(q_cnt)
    return round(sum(math.sqrt((p_cnt.get(k, 0) / tp) * (q_cnt.get(k, 0) / tq)) for k in keys), 4)


def _run_independent_d4_only(args: argparse.Namespace) -> None:
    print("=" * 74)
    print(f"  INDEPENDENT D4-ONLY IBM QUANTUM SUBMISSION")
    print(f"  Circuit: regev_n15_distinct_d4")
    print(f"  Shots: {args.shots}")
    print(f"  Prior relation r: [{args.prev_job_r}]")
    print("=" * 74)
    prev_r = [int(x.strip()) for x in args.prev_job_r.split(",")]
    assert len(prev_r) == 4, f"--prev-job-r must have 4 ints, got {prev_r}"
    api_key = os.environ.get("IBM_QUANTUM_API_KEY", "")
    crn = os.environ.get("IBM_QUANTUM_CRN", "")
    if not api_key or not crn:
        print("ERROR: Set IBM_QUANTUM_API_KEY and IBM_QUANTUM_CRN.", file=sys.stderr)
        sys.exit(1)
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    svc = QiskitRuntimeService(channel="ibm_cloud", token=api_key, instance=crn)
    backend = svc.backend(args.backend)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    distinct_d4, specs = build_regev_distinct_d4()
    print(f"\nCircuit '{distinct_d4.name}' specs: {specs}")
    isa = pm.run(distinct_d4)
    ops = isa.count_ops()
    isa_metrics = {"name": distinct_d4.name, "logical_qubits": distinct_d4.num_qubits,
        "cz_count": int(ops.get("cz", 0)), "reset_count": int(ops.get("reset", 0)),
        "if_else_count": int(ops.get("if_else", 0)), "isa_depth": int(isa.depth())}
    print(f"  ISA metrics: cz={isa_metrics['cz_count']} resets={isa_metrics['reset_count']} "
          f"if_else={isa_metrics['if_else_count']} depth={isa_metrics['isa_depth']}")
    print(f"\nSubmitting to {backend.name} ({args.shots} shots)...")
    t0 = time.time()
    job = SamplerV2(mode=backend).run([isa], shots=args.shots)
    job_id = job.job_id()
    print(f"Submitted IBM QPU Job ID: {job_id}")
    res = job.result()
    wall_s = round(time.time() - t0, 2)
    qpu_metrics = job.metrics()
    reg = list(res[0].data.values())[0]
    all_shots: List[str] = reg.get_bitstrings()
    print(f"  Got {len(all_shots)} bitstrings in {wall_s}s")
    ho_result = analyze_distinct_d4_holdout(all_shots, known_relation=prev_r)
    report = {"experiment": "independent_d4_only", "circuit": "regev_n15_distinct_d4",
        "backend": backend.name, "job_id": job_id, "shots": args.shots,
        "split_protocol": f"Chronological shot split: train=[0:{args.shots//2}), heldout=[{args.shots//2}:{args.shots})",
        "wall_s": wall_s, "qpu_usage": qpu_metrics.get("usage"),
        "timestamps": qpu_metrics.get("timestamps"), "isa_metrics": isa_metrics,
        "distinct_d4_results": ho_result, "raw_bitstrings": all_shots}
    out_path = args.out if os.path.isabs(args.out) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), args.out)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved independent d4 report -> {out_path}")
    rr = ho_result["fpylll_recovered_on_train"]
    print(f"  Fresh fpylll recovery: {rr or 'NONE'} -> factors {ho_result['recovered_factors_n15']}")
    print(f"  Held-out orthogonality (fpylll): {ho_result['heldout_orthogonal_rate']} Z={ho_result['heldout_z_vs_50pct']}")
    if "prev_relation_orthogonal_rate" in ho_result:
        print(f"  Prior relation r={prev_r} orthogonal: {ho_result['prev_relation_orthogonal_rate']} "
              f"Z={ho_result['prev_relation_z_vs_50pct']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Held-Out, Distinct-Generator & True-U^2 RNS Validation")
    parser.add_argument("--sim-only", action="store_true", help="Run ideal Statevector sim only")
    parser.add_argument("--dry-run", action="store_true", help="Transpile only, no IBM submit")
    parser.add_argument("--shots", type=int, default=4096, help="Shots per circuit")
    parser.add_argument("--backend", type=str, default="ibm_marrakesh", help="IBM Quantum backend")
    parser.add_argument("--out", type=str, default="part8_ibm_followup_report.json", help="Output JSON path")
    parser.add_argument("--independent-d4-only", action="store_true",
        help="Submit ONLY regev_n15_distinct_d4 as separate IBM job")
    parser.add_argument("--prev-job-r", type=str, default="0,-1,0,-2",
        help="Comma-separated relation vector from Job dca2cno6hquc73a6r8b0")
    args = parser.parse_args()

    if args.independent_d4_only:
        if args.out == "part8_ibm_followup_report.json":
            args.out = "part9_ibm_independent_d4_report.json"
        _run_independent_d4_only(args)
        return

    bell_zz, bell_xx = build_bell_zz_and_xx()
    distinct_d4, _ = build_regev_distinct_d4()
    rns3_true = build_rns_3ch_true_u2_u1()
    d8_holdout, _ = build_n15_scaled_streaming(8)
    circuits = [bell_zz, bell_xx, distinct_d4, rns3_true, d8_holdout]

    print("=" * 74)
    print(" Step 1: Ideal Dynamic Statevector Verification (with if_test Sdg feedback)")
    print("=" * 74)
    ideal_rns_dist = {}
    for qc_item in circuits:
        cnts, raw_l = simulate_dynamic_iftest(qc_item, shots=512)
        print(f"  [SIM OK] {qc_item.name:<28} unique={len(cnts)}")
        if qc_item is bell_zz or qc_item is bell_xx:
            assert set(cnts.keys()).issubset({"00", "11"}), f"Bell failed: {cnts}"
        elif qc_item is distinct_d4:
            ho = analyze_distinct_d4_holdout(raw_l)
            assert ho["recovered_factors_n15"] == [3, 5] and ho["heldout_orthogonal_rate"] == 1.0, ho
        elif qc_item is rns3_true:
            ideal_rns_dist = cnts
            mod3_lsb_ok = sum(v for k, v in cnts.items() if k[5] == "0")
            assert mod3_lsb_ok == 512, cnts
        elif qc_item is d8_holdout:
            ho8 = analyze_d8_holdout(raw_l)
            assert ho8["recovered_factors_n15"] == [3, 5] and ho8["heldout_orthogonal_rate"] == 1.0, ho8

    if args.sim_only:
        print("\nAll 5 follow-up circuits passed noiseless Statevector verification.")
        return

    api_key = os.environ.get("IBM_QUANTUM_API_KEY", "")
    crn = os.environ.get("IBM_QUANTUM_CRN", "")
    if not api_key or not crn:
        print("ERROR: Set IBM_QUANTUM_API_KEY and IBM_QUANTUM_CRN.", file=sys.stderr)
        sys.exit(1)

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    svc = QiskitRuntimeService(channel="ibm_cloud", token=api_key, instance=crn)
    backend = svc.backend(args.backend)
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)

    isa_circuits, isa_metrics = [], []
    print(f"\nTranspiling 5 circuits for {backend.name}...")
    for q in circuits:
        isa = pm.run(q)
        ops = isa.count_ops()
        m = {"name": q.name, "logical_qubits": q.num_qubits,
            "cz_count": int(ops.get("cz", 0)), "reset_count": int(ops.get("reset", 0)),
            "if_else_count": int(ops.get("if_else", 0)), "isa_depth": int(isa.depth())}
        isa_circuits.append(isa)
        isa_metrics.append(m)
        print(f"  {q.name:<28} cz={m['cz_count']:>3} resets={m['reset_count']:>2} if_else={m['if_else_count']:>2} depth={m['isa_depth']:>4}")

    if args.dry_run:
        print("\nDry-run complete (5 circuits transpiled, no IBM submit).")
        return

    print(f"\nSubmitting 5 circuits to {backend.name} ({args.shots} shots each)...")
    t0 = time.time()
    job = SamplerV2(mode=backend).run(isa_circuits, shots=args.shots)
    job_id = job.job_id()
    print(f"Submitted IBM QPU Job ID: {job_id}")
    res = job.result()
    wall_s = round(time.time() - t0, 2)

    ho_results = {}
    names = ["bell_zz_witness", "bell_xx_witness", "regev_n15_distinct_d4",
             "rns_3ch_true_u2_u1", "regev_n15_d8_holdout"]
    for i, qname in enumerate(names):
        reg = list(res[i].data.values())[0]
        raw = reg.get_bitstrings()
        if qname == "regev_n15_distinct_d4":
            ho_results[qname] = analyze_distinct_d4_holdout(raw)
        elif qname == "regev_n15_d8_holdout":
            ho_results[qname] = analyze_d8_holdout(raw)
        else:
            ho_results[qname] = {"counts": dict(Counter(raw)), "shots": len(raw)}

    report = {"experiment": "ibm_followup_validation", "backend": backend.name,
        "job_id": job_id, "shots": args.shots,
        "split_protocol": "Chronological SamplerV2 shot array split: train=[0:2048), heldout=[2048:4096]",
        "wall_s": wall_s, "isa_metrics": isa_metrics, "results": ho_results,
        "raw_bitstrings": {k: list(v.get("counts", {}).keys())[:10] if isinstance(v, dict) else [] for k, v in ho_results.items()}}

    out_path = args.out if os.path.isabs(args.out) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), args.out)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report -> {out_path}")

    for qname, h in ho_results.items():
        if "fpylll_recovered_on_train" in h:
            print(f"  {qname:<30}: train->{h.get('fpylll_recovered_on_train','?')} factors->{h.get('recovered_factors_n15','?')} heldout_ortho={h.get('heldout_orthogonal_rate','?')}")
        elif "counts" in h:
            print(f"  {qname:<30}: {min(h['counts'].values())/args.shots:.3f}-{max(h['counts'].values())/args.shots:.3f} prob")
    print("done.")


if __name__ == "__main__":
    main()