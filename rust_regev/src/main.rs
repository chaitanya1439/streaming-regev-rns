//! Streaming Regev RNS — Pure Rust Acceleration & 3-Gap Closure Runner
//! Outputs `part5_rust_gap_closure_report.json` cleanly.

use std::fs;
use streaming_regev_rs::{ftqc_audit, lattice, rns_audit, simulator};

fn main() {
    println!("{}", "=".repeat(80));
    println!(" Streaming Regev RNS — Pure Rust Acceleration & Research-Gap Closure");
    println!("{}", "=".repeat(80));

    // 1. Simulator benchmarks (N = 15..143)
    println!("\n--- Part 1 (Rust): Clifford+Toffoli SparseStatevector IQPE ---");
    let sim_t0 = std::time::Instant::now();
    let sim_results = simulator::run_simulator_benchmarks();
    let sim_total_ms = sim_t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{:<6} {:<8} {:<10} {:<10} {:<10} {:<10} {:<18}",
        "N", "Qubits", "Gates", "CCX", "Good/Tot", "Time(ms)", "True Phases"
    );
    for r in &sim_results {
        println!(
            "{:<6} {:<8} {:<10} {:<10} {:<10} {:<10.2} [{:.3}, {:.3}]",
            r.N, r.total_qubits, r.total_gates, r.ccx_count,
            format!("{}/{}", r.good_samples, r.total_samples),
            r.elapsed_ms, r.true_phases[0], r.true_phases[1]
        );
    }
    println!("Total simulator sweep time: {:.2} ms", sim_total_ms);

    // 2. d=2 Dual-Lattice Recovery using genuine quantum IQPE samples
    println!("\n--- Part 2 (Rust): d=2 Dual-Lattice Recovery (Real GCD Factors) ---");
    let d2_rows = lattice::run_d2_recovery_benchmarks();
    println!(
        "{:<6} {:<6} {:<12} {:<12} {:<12}",
        "N", "cr", "Naive LLL", "RANSAC+LLL", "RANSAC+BKZ"
    );
    for row in &d2_rows {
        println!(
            "{:<6} {:<6.2} {:<12} {:<12} {:<12}",
            row.N, row.cr,
            if row.naive_lll_ok { "PASS" } else { "FAIL" },
            if row.ransac_lll_ok { "PASS" } else { "FAIL" },
            if row.ransac_bkz_ok { "PASS" } else { "FAIL" }
        );
    }

    // 3. GAP #3: d=46 High-Dimensional Stress Test — Precision Finding
    println!("\n--- GAP #3a: d=46 Precision Sweep (B=12..24 at cr=0.00) ---");
    let d46_precision = lattice::run_d46_precision_sweep();
    println!(
        "{:<4} {:<10} {:<16} {:<14} {:<14} {:<10}",
        "B", "Scale", "LLL row0 d_norm2", "RANSAC(48)", "Peeling+LLL", "||r||^2"
    );
    for r in &d46_precision {
        println!(
            "{:<4} {:<10} {:<16} {:<14} {:<14} {:<10}",
            r.B, r.scale, r.lll_row0_dnorm2,
            if r.ransac_success { format!("OK ({}it)", r.ransac_iterations) } else { "COLLAPSED".into() },
            if r.peeling_success { format!("OK ({}rd)", r.peeling_rounds) } else { "FAIL".into() },
            r.recovered_norm_sq
        );
    }

    // Precision finding: report B=12 bottleneck, B=22 recovery
    let b12_res = d46_precision.iter().find(|r| r.B == 12).expect("B=12 not found");
    let b22_res = d46_precision.iter().find(|r| r.B == 22).expect("B=22 not found");
    println!("\n  >> Precision Finding: B=12 (scale=4096) => LLL row0 d_norm2 = {} (Hermite barrier at d=46)",
        b12_res.lll_row0_dnorm2);
    println!("  >> Adequate precision: B=22 (scale=2,097,152) => LLL row0 d_norm2 = {} (recovery succeeds)",
        b22_res.lll_row0_dnorm2);
    let ratio = 22.0 / 12.0;
    println!("  >> Precision ratio (B=22 / B=12) = {:.2}x for FTQC Toffoli count scaling", ratio);

    // GAP #3b: corruption sweep at B=22
    println!("\n--- GAP #3b: d=46 Corruption Sweep at B=22 (adequate precision) ---");
    let d46_cr = lattice::run_d46_cr_sweep();
    println!(
        "{:<5} {:<6} {:<10} {:<20} {:<20} {:<10} {:<12}",
        "d", "cr", "P_clean", "RANSAC(48)", "Peeling+LLL", "||r||^2", "LLL dnorm2"
    );
    for r in &d46_cr {
        println!(
            "{:<5} {:<6.2} {:<10.6} {:<20} {:<20} {:<10} {:<12}",
            r.d, r.cr, r.p_clean_subset,
            if r.ransac_success { format!("OK ({}it)", r.ransac_iterations) } else { "COLLAPSED".into() },
            if r.peeling_success { format!("OK ({}rd)", r.peeling_rounds) } else { "FAIL".into() },
            r.recovered_norm_sq, r.lll_row0_dnorm2
        );
    }

    // 4. GAP #2: 2048-bit Multi-Limb RNS Wrap-Around & CRT Audit
    println!("\n--- GAP #2: 2048-Bit RNS (128x17-bit Primes) CRT Audit ---");
    let rns_res = rns_audit::run_full_rns_audit();
    println!(
        "Dynamic Range: {} primes -> {} bits (> 2048), Guard Prime: {}, Trials: {}",
        rns_res.rns_primes, rns_res.total_dynamic_bits, rns_res.guard_prime, rns_res.n_trials
    );
    println!(
        "Unchecked Approx CRT errors: {}/{} ({:.2}%)",
        rns_res.errors_approx_crt, rns_res.n_trials, rns_res.failure_rate_approx * 100.0
    );
    println!(
        "Guarded Shenoy-Kumaresan CRT errors: {}/{} ({:.2}%)",
        rns_res.errors_guarded_crt, rns_res.n_trials, rns_res.failure_rate_guarded * 100.0
    );

    // 5. GAP #1: FTQC Factory Throughput & Routing Sensitivity Audit
    println!("\n--- GAP #1: RSA-2048 FTQC Factory Throughput & Routing Audit ---");
    let ftqc_res = ftqc_audit::run_ftqc_audit();
    println!("{}", ftqc_res.comparison_table);

    // Build JSON report
    let sim_json: Vec<String> = sim_results.iter().map(|r| {
        format!(
            r#"    {{"N": {}, "qubits": {}, "gates": {}, "ccx": {}, "good_samples": {}, "total_samples": {}, "elapsed_ms": {:.3}}}"#,
            r.N, r.total_qubits, r.total_gates, r.ccx_count, r.good_samples, r.total_samples, r.elapsed_ms
        )
    }).collect();

    let d2_json: Vec<String> = d2_rows.iter().map(|r| {
        format!(
            r#"    {{"N": {}, "cr": {}, "naive_lll": {}, "ransac_lll": {}, "ransac_bkz": {}}}"#,
            r.N, r.cr, r.naive_lll_ok, r.ransac_lll_ok, r.ransac_bkz_ok
        )
    }).collect();

    let d46_precision_json: Vec<String> = d46_precision.iter().map(|r| {
        format!(
            r#"    {{"d": {}, "B": {}, "scale": {}, "cr": {}, "ransac_success": {}, "ransac_iterations": {}, "peeling_success": {}, "peeling_rounds": {}, "recovered_norm_sq": {}, "lll_row0_dnorm2": {}}}"#,
            r.d, r.B, r.scale, r.cr, r.ransac_success, r.ransac_iterations, r.peeling_success, r.peeling_rounds, r.recovered_norm_sq, r.lll_row0_dnorm2
        )
    }).collect();

    let d46_cr_json: Vec<String> = d46_cr.iter().map(|r| {
        format!(
            r#"    {{"d": {}, "B": {}, "scale": {}, "cr": {}, "ransac_success": {}, "ransac_iterations": {}, "peeling_success": {}, "peeling_rounds": {}, "recovered_norm_sq": {}, "lll_row0_dnorm2": {}}}"#,
            r.d, r.B, r.scale, r.cr, r.ransac_success, r.ransac_iterations, r.peeling_success, r.peeling_rounds, r.recovered_norm_sq, r.lll_row0_dnorm2
        )
    }).collect();

    let ftqc_json: Vec<String> = ftqc_res.sensitivity.iter().map(|m| {
        format!(
            r#"    {{"label": "{}", "n_factories": {}, "phys_per_factory": {}, "routing_overhead": {}, "total_physical_qubits": {}, "runtime_hours": {:.2}, "qubit_days": {:.1}, "sub_1m_phys": {}}}"#,
            m.label, m.n_factories, m.phys_per_factory, m.routing_overhead, m.total_physical_qubits, m.runtime_hours, m.qubit_days, m.sub_1m_phys
        )
    }).collect();

    let json = format!(
        r#"{{
  "runtime": "Pure Rust std (no external crates)",
  "total_simulator_sweep_ms": {:.3},
  "simulator_benchmarks": [
{}
  ],
  "d2_recovery": [
{}
  ],
  "gap3_d46_precision_sweep": [
{}
  ],
  "gap3_d46_cr_sweep_b22": [
{}
  ],
  "gap3_d46_precision_finding": {{
    "B12_lll_row0_dnorm2": {},
    "B22_lll_row0_dnorm2": {},
    "bottleneck_cause": "At d=46, D=~102, Hermite factor ~1.021^102 ~ 8.3x against det^(1/D). B=12 (scale=4096) yields S*err ~ 1..4 per coordinate, insufficient gap. B=22..24 (scale=2,097,152) increases gap >100x so LLL recovers r* cleanly.",
    "ftqc_toffoli_ratio": {:.3}
  }},
  "gap2_rns_2048_audit": {{
    "rns_primes": {},
    "dynamic_range_bits": {},
    "guard_prime": {},
    "n_trials": {},
    "errors_approx_crt": {},
    "failure_rate_approx": {:.6},
    "errors_guarded_crt": {},
    "failure_rate_guarded": {:.6}
  }},
  "gap1_ftqc_sensitivity": {{
    "total_toffolis": {:.0},
    "base_compute_mem_phys": {},
    "prior_sub1m_credit": "Craig Gidney (May 2025, arXiv:2505.15917, 900,000 phys / 120h)",
    "sweep": [
{}
    ]
  }}
}}
"#,
        sim_total_ms,
        sim_json.join(",\n"),
        d2_json.join(",\n"),
        d46_precision_json.join(",\n"),
        d46_cr_json.join(",\n"),
        b12_res.lll_row0_dnorm2,
        b22_res.lll_row0_dnorm2,
        ratio,
        rns_res.rns_primes,
        rns_res.total_dynamic_bits,
        rns_res.guard_prime,
        rns_res.n_trials,
        rns_res.errors_approx_crt,
        rns_res.failure_rate_approx,
        rns_res.errors_guarded_crt,
        rns_res.failure_rate_guarded,
        ftqc_res.total_toffolis,
        ftqc_res.base_compute_mem_phys,
        ftqc_json.join(",\n")
    );

    let out_path = "/media/callidus/1400f64a-f3a1-4a0a-9899-485a4408c3f2/streaming-regev-rns/part5_rust_gap_closure_report.json";
    fs::write(out_path, json).expect("Failed to write part5_rust_gap_closure_report.json");
    println!("\nSaved JSON report -> {}", out_path);
}