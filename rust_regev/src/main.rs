//! Streaming Regev RNS - Pure Rust Acceleration & 3-Gap Closure Runner
//!
//! Implements full M>N^2 (>4096-bit) 256-prime RNS audit, zero-warning FTQC with single-base
//! 256-channel Toffolis metric, and honest Dd/synthetic GSO labeling.

use std::fs;
use streaming_regev_rs::{ftqc_audit, lattice, rns_audit, simulator};

fn run_i128_d46_benchmarks() -> (Vec<lattice::D46StressResult>, Vec<lattice::D46StressResult>) {
    println!("\n--- i128 Basis + 106-bit Dd GSO (Planted Synthetic d=46): Precision Sweep (B=12..24, cr=0.00) ---");
    let precision = lattice::run_d46_i128_precision_sweep();
    println!("{:<4} {:<10} {:<16} {:<14} {:<14} {:<10}", "B", "Scale", "LLL dnorm2", "RANSAC", "Peeling", "||r||^2");
    for r in &precision {
        println!("{:<4} {:<10} {:<16} {:<14} {:<14} {:<10}", r.B, r.scale, r.lll_row0_dnorm2,
            if r.ransac_success { format!("OK ({}it)", r.ransac_iterations) } else { "COLLAPSED".into() },
            if r.peeling_success { format!("OK ({}rd)", r.peeling_rounds) } else { "FAIL".into() },
            r.recovered_norm_sq);
    }
    println!("\n--- i128 Basis + 106-bit Dd GSO (Planted Synthetic d=46): Corruption Sweep at B=24 ---");
    let cr_sweep = lattice::run_d46_i128_cr_sweep();
    println!("{:<5} {:<6} {:<10} {:<20} {:<20} {:<10} {:<12}", "d", "cr", "P_clean", "RANSAC(48)", "Peeling+LLL", "||r||^2", "LLL dnorm2");
    for r in &cr_sweep {
        println!("{:<5} {:<6.2} {:<10.6} {:<20} {:<20} {:<10} {:<12}",
            r.d, r.cr, r.p_clean_subset,
            if r.ransac_success { format!("OK ({}it)", r.ransac_iterations) } else { "COLLAPSED".into() },
            if r.peeling_success { format!("OK ({}rd)", r.peeling_rounds) } else { "FAIL".into() },
            r.recovered_norm_sq, r.lll_row0_dnorm2);
    }
    (precision, cr_sweep)
}

fn main() {
    println!("{}", "=".repeat(80));
    println!(" Streaming Regev RNS - Pure Rust Acceleration & Research-Gap Closure");
    println!(" Lattice.rs: i128 exact basis updates + 106-bit Double-Double (Dd) GSO");
    println!(" on planted synthetic d=46 instances (NOT exact-rational GSO, NOT real RSA");
    println!(" Recovery: ransac_success=false & peeling_success=false at pure-Rust LLL;");
    println!(" GMP/fplll BKZ required for actual r* recovery at d=46.");
    println!("{}", "=".repeat(80));

    let sim_t0 = std::time::Instant::now();
    let sim_results = simulator::run_simulator_benchmarks();
    let sim_total_ms = sim_t0.elapsed().as_secs_f64() * 1000.0;
    println!("\n--- Part 1: Clifford+Toffoli SparseStatevector IQPE [{:.2} ms] ---", sim_total_ms);
    println!("{:<6} {:<8} {:<10} {:<10} {:<10} {:<10}", "N", "Qubits", "Gates", "CCX", "Good/Tot", "Time(ms)");
    for r in &sim_results {
        println!("{:<6} {:<8} {:<10} {:<10} {:<10} {:<10.2}", r.N, r.total_qubits, r.total_gates, r.ccx_count,
            format!("{}/{}", r.good_samples, r.total_samples), r.elapsed_ms);
    }

    println!("\n--- Part 2: d=2 Dual-Lattice Recovery ---");
    let d2_rows = lattice::run_d2_recovery_benchmarks();
    println!("{:<6} {:<6} {:<12} {:<12} {:<12}", "N", "cr", "Naive", "RANSAC+LLL", "RANSAC+BKZ");
    for row in &d2_rows {
        println!("{:<6} {:<6.2} {:<12} {:<12} {:<12}",
            row.N, row.cr, if row.naive_lll_ok { "PASS" } else { "FAIL" },
            if row.ransac_lll_ok { "PASS" } else { "FAIL" },
            if row.ransac_bkz_ok { "PASS" } else { "FAIL" });
    }

    println!("\n--- GAP #3a: d=46 Precision Sweep (f64, B=12..24, cr=0.00) ---");
    let d46_precision = lattice::run_d46_precision_sweep();
    println!("{:<4} {:<10} {:<16} {:<14} {:<14} {:<10}", "B", "Scale", "LLL dnorm2", "RANSAC", "Peeling", "||r||^2");
    for r in &d46_precision {
        println!("{:<4} {:<10} {:<16} {:<14} {:<14} {:<10}",
            r.B, r.scale, r.lll_row0_dnorm2,
            if r.ransac_success { format!("OK ({}it)", r.ransac_iterations) } else { "COLLAPSED".into() },
            if r.peeling_success { format!("OK ({}rd)", r.peeling_rounds) } else { "FAIL".into() },
            r.recovered_norm_sq);
    }
    let (d46_i128_precision, d46_i128_cr) = run_i128_d46_benchmarks();
    let b12_res = d46_precision.iter().find(|r| r.B == 12).expect("B=12");
    let b22_res = d46_precision.iter().find(|r| r.B == 22).expect("B=22");
    let b22_i128 = d46_i128_precision.iter().find(|r| r.B == 22).expect("i128 B=22");
    let b12_i128 = d46_i128_precision.iter().find(|r| r.B == 12).expect("i128 B=12");
    let ratio = 22.0 / 12.0;
    println!("\n  >> f64: B=12 d_norm2={} B=22 d_norm2={}", b12_res.lll_row0_dnorm2, b22_res.lll_row0_dnorm2);
    println!("  >> i128: B=12 d_norm2={} B=22 d_norm2={}", b12_i128.lll_row0_dnorm2, b22_i128.lll_row0_dnorm2);
    println!("  >> FTQC B=22/B=12 Toffoli ratio = {:.2}x", ratio);

    println!("\n--- GAP #3b: d=46 Corruption Sweep at B=22 (f64) ---");
    let d46_cr = lattice::run_d46_cr_sweep();
    println!("{:<5} {:<6} {:<10} {:<20} {:<20} {:<10} {:<12}", "d", "cr", "P_clean", "RANSAC(48)", "Peeling+LLL", "||r||^2", "LLL dnorm2");
    for r in &d46_cr {
        println!("{:<5} {:<6.2} {:<10.6} {:<20} {:<20} {:<10} {:<12}",
            r.d, r.cr, r.p_clean_subset,
            if r.ransac_success { format!("OK ({}it)", r.ransac_iterations) } else { "COLLAPSED".into() },
            if r.peeling_success { format!("OK ({}rd)", r.peeling_rounds) } else { "FAIL".into() },
            r.recovered_norm_sq, r.lll_row0_dnorm2);
    }

    println!("\n====== GAP #2: True RSA-2048 M > N^2 (4096-bit) RNS AUDIT ======");
    let (rns_128_res, rns_256_res) = rns_audit::run_full_rns_audit();
    println!("  128 primes: M={} bits < 4096, errors_approx={}, errors_guarded={}",
        rns_128_res.total_dynamic_bits, rns_128_res.errors_approx_crt, rns_128_res.errors_guarded_crt);
    println!("  256 primes: M={} bits > 4096, errors_approx={}, errors_guarded={}",
        rns_256_res.total_dynamic_bits, rns_256_res.errors_approx_crt, rns_256_res.errors_guarded_crt);

    println!("\n--- GAP #2b: 256-RNS Adversarial 2048-bit Mod-Mul ---");
    let (rns_256_adv_cases, rns_256_adv_errors) = rns_audit::verify_256_rns_adversarial_2048_mod_mul();
    println!("  adversarial cases={}, errors={}", rns_256_adv_cases, rns_256_adv_errors);

    println!("\n--- GAP #1b: 17-bit RNS Quantum Channel (Full Clifford+Toffoli ctrl_mod_mul) ---");
    let rns_quantum_res = simulator::verify_17bit_rns_ctrl_mod_mul_quantum();
    println!("  prime={}, bits={}, total_qubits={}, ccx_count={}, total_gates={}, tests_passed={}, tests_total={}",
        rns_quantum_res.prime, rns_quantum_res.bits, rns_quantum_res.total_qubits,
        rns_quantum_res.ccx_count, rns_quantum_res.total_gates,
        rns_quantum_res.tests_passed, rns_quantum_res.tests_total);

    println!("\n--- GAP #1: RSA-2048 FTQC Factory Throughput & Routing ---");
    let ftqc_res = ftqc_audit::run_ftqc_audit();
    println!("{}", ftqc_res.comparison_table);

    // Build JSON with honest labeling
    let sim_json: Vec<String> = sim_results.iter().map(|r| format!(
        r#"    {{"N": {}, "qubits": {}, "gates": {}, "ccx": {}, "good_samples": {}, "total_samples": {}, "elapsed_ms": {:.3}}}"#,
        r.N, r.total_qubits, r.total_gates, r.ccx_count, r.good_samples, r.total_samples, r.elapsed_ms)).collect();
    let d2_json: Vec<String> = d2_rows.iter().map(|r| format!(
        r#"    {{"N": {}, "cr": {}, "naive_lll": {}, "ransac_lll": {}, "ransac_bkz": {}}}"#,
        r.N, r.cr, r.naive_lll_ok, r.ransac_lll_ok, r.ransac_bkz_ok)).collect();
    let d46_p_json: Vec<String> = d46_precision.iter().map(|r| format!(
        r#"    {{"d": {}, "B": {}, "scale": {}, "cr": {}, "ransac_success": {}, "ransac_iterations": {}, "peeling_success": {}, "peeling_rounds": {}, "recovered_norm_sq": {}, "lll_row0_dnorm2": {}}}"#,
        r.d, r.B, r.scale, r.cr, r.ransac_success, r.ransac_iterations, r.peeling_success, r.peeling_rounds, r.recovered_norm_sq, r.lll_row0_dnorm2)).collect();
    let d46i_p_json: Vec<String> = d46_i128_precision.iter().map(|r| format!(
        r#"    {{"d": {}, "B": {}, "scale": {}, "cr": {}, "ransac_success": {}, "ransac_iterations": {}, "peeling_success": {}, "peeling_rounds": {}, "recovered_norm_sq": {}, "lll_row0_dnorm2": {}}}"#,
        r.d, r.B, r.scale, r.cr, r.ransac_success, r.ransac_iterations, r.peeling_success, r.peeling_rounds, r.recovered_norm_sq, r.lll_row0_dnorm2)).collect();
    let d46i_cr_json: Vec<String> = d46_i128_cr.iter().map(|r| format!(
        r#"    {{"d": {}, "B": {}, "scale": {}, "cr": {}, "ransac_success": {}, "ransac_iterations": {}, "peeling_success": {}, "peeling_rounds": {}, "recovered_norm_sq": {}, "lll_row0_dnorm2": {}}}"#,
        r.d, r.B, r.scale, r.cr, r.ransac_success, r.ransac_iterations, r.peeling_success, r.peeling_rounds, r.recovered_norm_sq, r.lll_row0_dnorm2)).collect();
    let d46_cr_json: Vec<String> = d46_cr.iter().map(|r| format!(
        r#"    {{"d": {}, "B": {}, "scale": {}, "cr": {}, "ransac_success": {}, "ransac_iterations": {}, "peeling_success": {}, "peeling_rounds": {}, "recovered_norm_sq": {}, "lll_row0_dnorm2": {}}}"#,
        r.d, r.B, r.scale, r.cr, r.ransac_success, r.ransac_iterations, r.peeling_success, r.peeling_rounds, r.recovered_norm_sq, r.lll_row0_dnorm2)).collect();
    let ftqc_json: Vec<String> = ftqc_res.sensitivity.iter().map(|m| format!(
        r#"    {{"label": "{}", "B": {}, "n_factories": {}, "phys_per_factory": {}, "routing_overhead": {}, "total_physical_qubits": {}, "runtime_hours": {:.2}, "runtime_hours_compiled_128": {:.2}, "runtime_hours_compiled_256": {:.2}, "qubit_days": {:.1}, "qubit_days_compiled_128": {:.1}, "sub_1m_phys": {}}}"#,
        m.label, m.B, m.n_factories, m.phys_per_factory, m.routing_overhead, m.total_physical_qubits, m.runtime_hours, m.runtime_hours_compiled_128, m.runtime_hours_compiled_256, m.qubit_days, m.qubit_days_compiled_128, m.sub_1m_phys)).collect();

    let prefix = r#"{"runtime":"Pure Rust std (no external crates)","#;
    let json_body = format!(
        concat!(
            r#""lattice_note":"i128 exact basis updates + 106-bit Dd GSO on planted synthetic d=46 (diagnostics only, NOT r* recovery)","#,
            r#""total_simulator_sweep_ms":{:.3},"simulator":[{}],"d2_recovery":[{}],"#,
            r#""d46_f64_precision":[{}],"d46_f64_cr":[{}],"d46_i128_precision":[{}],"d46_i128_cr":[{}],"#,
            r#""d46_finding":{{"f64_b12_dnorm2":{},"f64_b22_dnorm2":{},"i128_b12_dnorm2":{},"i128_b22_dnorm2":{},"toffoli_ratio":{:.3}}},"#,
            r#""rns_audit":{{"primes_128":{{"n":{},"m_bits":{},"n_trials":{},"err_guarded":{}}},"primes_256":{{"n":{},"m_bits":{},"n_trials":{},"err_guarded":{}}}}},"#,
            r#""rns_256_adversarial_cases":{},"rns_256_adversarial_errors":{},"#,
            r#""rns_17bit_quantum_channel":{{"prime":{},"bits":{},"total_qubits":{},"ccx_count":{},"total_gates":{},"tests_passed":{},"tests_total":{}}},"#,
            r#""ftqc":{{"toffolis":{:.0},"rns_256_toffolis":{:.0},"base_phys":{},"sub1m":"conditional_zero_routing_baseline_only","assumptions_status":"conditional_zero_routing_baseline_not_full_arch_validation","sweep":[{}]}}"#
        ),
        sim_total_ms, sim_json.join(","), d2_json.join(","),
        d46_p_json.join(","), d46_cr_json.join(","),
        d46i_p_json.join(","), d46i_cr_json.join(","),
        b12_res.lll_row0_dnorm2, b22_res.lll_row0_dnorm2,
        b12_i128.lll_row0_dnorm2, b22_i128.lll_row0_dnorm2, ratio,
        rns_128_res.rns_primes, rns_128_res.total_dynamic_bits,
        rns_128_res.n_trials, rns_128_res.errors_guarded_crt,
        rns_256_res.rns_primes, rns_256_res.total_dynamic_bits,
        rns_256_res.n_trials, rns_256_res.errors_guarded_crt,
        rns_256_adv_cases, rns_256_adv_errors,
        rns_quantum_res.prime, rns_quantum_res.bits,
        rns_quantum_res.total_qubits, rns_quantum_res.ccx_count,
        rns_quantum_res.total_gates, rns_quantum_res.tests_passed,
        rns_quantum_res.tests_total,
        ftqc_res.total_toffolis, ftqc_res.rns_single_base_256_toffolis,
        ftqc_res.base_compute_mem_phys, ftqc_json.join(",")
    );
    let full_json = format!("{}{}}}", prefix, json_body);
    let out_path = "/media/callidus/1400f64a-f3a1-4a0a-9899-485a4408c3f2/streaming-regev-rns/part5_rust_gap_closure_report.json";
    fs::write(out_path, &full_json).expect("Failed to write report");
    println!("\nSaved JSON report -> {}", out_path);
}