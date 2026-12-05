//! GAP #3: Honest Magic-State Factory Throughput & Surface-Code Sensitivity Audit
//! 
//! Uses exact parameters from rsa2048_ftqc_benchmark.py:
//!   - Active RNS ALU: n_active = 220 logical @ 2*23^2 = 1,058 phys/log -> 232,760 phys
//!   - Yoked memory:   n_mem = 1,024 logical @ 520 phys/log -> 532,480 phys
//!   - Base ALU + mem: 765,240 phys
//!   - Total Toffolis (B=12 baseline): 10,291,470,336
//!   - Single-base 256-RNS channels: total_toffolis * 2 = 20,582,940,672
//!   (256 channels vs 128 = 2x Toffolis unless dual-base Bajard/Montgomery RNS is used)
//!
//! Precision-adjusted:
//!   - B=22 ratio = 22/12 = 1.833x -> ~18.86B Toffolis, ~120.5h @ 1 factory
//!   - B=24 ratio = 24/12 = 2.0x   -> ~20.58B Toffolis, ~131.5h @ 1 factory
//!
//! Explicitly sweeps:
//!   - B value {12, 22, 24} precision tiers
//!   - n_factories in {1, 2, 4, 8}
//!   - routing_overhead in {0%, 20%, 35%}
//!
//! Honest notes:
//!   - 905,240 phys = conditional zero-routing baseline (+20% routing = 1,086,288 > 1M)
//!   - Single-base 256-RNS needs 2x Toffolis (dual-base Bajard/Montgomery halves this)

#[derive(Clone, Debug)]
pub struct SensitivityRow {
    pub label: String,
    pub B: usize,
    pub n_factories: usize,
    pub phys_per_factory: u64,
    pub routing_overhead: f64,
    pub total_physical_qubits: u64,
    pub runtime_hours: f64,
    pub runtime_hours_compiled_128: f64,
    pub runtime_hours_compiled_256: f64,
    pub qubit_days: f64,
    pub qubit_days_compiled_128: f64,
    pub sub_1m_phys: bool,
}

#[derive(Clone, Debug)]
pub struct LiteratureRow {
    pub name: String,
    pub year: u16,
    pub logical_qubits: u64,
    pub physical_qubits: u64,
    pub toffolis: f64,
    pub runtime_hours: f64,
    pub qubit_days: f64,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct FTQCAuditResult {
    pub total_toffolis: f64,
    pub rns_single_base_256_toffolis: f64,
    pub compiled_128_rns_toffolis: f64,
    pub compiled_256_rns_toffolis: f64,
    pub compiled_vs_analytical_ratio: f64,
    pub base_compute_mem_phys: u64,
    pub literature: Vec<LiteratureRow>,
    pub sensitivity: Vec<SensitivityRow>,
    pub comparison_table: String,
}

/// Build FTQC audit including B=12 baseline, B=22, and B=24 precision-adjusted rows.
pub fn run_ftqc_audit() -> FTQCAuditResult {
    let regev_d = 46u64;
    let rns_moduli = 128u64;
    let toff_per_mod_mul = rns_moduli * (8 * 17 * 17); // 295,936
    let runs = regev_d + 4 + 13; // 63
    let b_per_dim = 12u64;
    let total_toffolis = (toff_per_mod_mul * b_per_dim * regev_d * runs) as f64; // 10,291,470,336
    let rns_single_base_256_toffolis = total_toffolis * 2.0; // 256/128 = 2x channels
    // Recalculate directly from validated compiled Cuccaro-Barenco 17-bit ctrl_mod_mul (6,205 CCX vs 2,312 analytical)
    let compiled_ccx_per_ch = 6_205.0_f64;
    let analytical_ccx_per_ch = (8 * 17 * 17) as f64; // 2,312
    let compiled_vs_analytical_ratio = compiled_ccx_per_ch / analytical_ccx_per_ch;
    let compiled_128_rns_toffolis = (compiled_ccx_per_ch * 128.0) * (b_per_dim * regev_d * runs) as f64;
    let compiled_256_rns_toffolis = compiled_128_rns_toffolis * 2.0;

    let active_phys = 220u64 * (2 * 23 * 23); // 232,760
    let memory_phys = 1024u64 * 520; // 532,480
    let base_phys = active_phys + memory_phys; // 765,240

    let literature = vec![
        LiteratureRow {
            name: "Gidney & Ekera (Lit '21)".into(),
            year: 2021,
            logical_qubits: 6_189,
            physical_qubits: 20_000_000,
            toffolis: 2.62e9,
            runtime_hours: 8.0,
            qubit_days: 6_666_667.0,
            note: "Baseline windowed QPE".into(),
        },
        LiteratureRow {
            name: "CFS (Lit '24, ePrint 2024/222, per run)".into(),
            year: 2024,
            logical_qubits: 1_730,
            physical_qubits: 62_000_000,
            toffolis: 6.87e10,
            runtime_hours: 120.0,
            qubit_days: 310_000_000.0,
            note: "Condensed Regev".into(),
        },
        LiteratureRow {
            name: "Gidney (Lit '25, arXiv:2505.15917)".into(),
            year: 2025,
            logical_qubits: 1_400,
            physical_qubits: 900_000,
            toffolis: 5.10e9,
            runtime_hours: 120.0,
            qubit_days: 4_500_000.0,
            note: "PRIOR published sub-1M qubit milestone".into(),
        },
        LiteratureRow {
            name: "Van Kirk & Gidney (Lit '26, arXiv:2610.06733)".into(),
            year: 2026,
            logical_qubits: 8_644,
            physical_qubits: 20_000_000,
            toffolis: 8.00e9,
            runtime_hours: 40.0,
            qubit_days: 33_333_333.0,
            note: "Full streaming Regev".into(),
        },
    ];

    let factory_configs = [
        ("Cultivation (140k @ 23us)", 140_000u64, 23.0_f64),
        ("CCZ Distillation (250k @ 40us)", 250_000u64, 40.0_f64),
    ];
    let n_factories_list = [1usize, 2, 4, 8];
    let routing_list = [0.0_f64, 0.20, 0.35];
    let b_values = [12usize, 22, 24];

    let mut sensitivity = Vec::new();

    for &b_val in &b_values {
        let ratio = b_val as f64 / 12.0_f64;
        let adjusted_toff = total_toffolis * ratio;
        for &(fname, f_phys, cadence_us) in &factory_configs {
            for &nf in &n_factories_list {
                for &rt in &routing_list {
                    let raw_phys = base_phys + (nf as u64) * f_phys;
                    let total_phys = ((raw_phys as f64) * (1.0 + rt)).round() as u64;
                    let eff_cadence_s = (cadence_us * 1e-6) * (1.0 + 0.5 * rt);
                    let runtime_h = (adjusted_toff * eff_cadence_s) / (nf as f64) / 3600.0;
                    let runtime_h_compiled_128 = runtime_h * compiled_vs_analytical_ratio;
                    let runtime_h_compiled_256 = runtime_h_compiled_128 * 2.0;
                    let qdays = (total_phys as f64) * runtime_h / 24.0;
                    let qdays_compiled_128 = (total_phys as f64) * runtime_h_compiled_128 / 24.0;
                    sensitivity.push(SensitivityRow {
                        label: format!("B={} {} x{}, +{:.0}% route", b_val, fname, nf, rt * 100.0),
                        B: b_val,
                        n_factories: nf,
                        phys_per_factory: f_phys,
                        routing_overhead: rt,
                        total_physical_qubits: total_phys,
                        runtime_hours: runtime_h,
                        runtime_hours_compiled_128: runtime_h_compiled_128,
                        runtime_hours_compiled_256: runtime_h_compiled_256,
                        qubit_days: qdays,
                        qubit_days_compiled_128: qdays_compiled_128,
                        sub_1m_phys: total_phys < 1_000_000,
                    });
                }
            }
        }
    }

    let mut table = String::new();
    table.push_str(&format!(
        "{:<6} {:<44} {:>10} | {:>8} | {:>9} | {:>9} | {:>10} | {:>7}\n",
        "B", "Configuration", "PhysQubits", "Analyt(h)", "Comp128(h)", "Comp256(h)", "CompQDays", "<1M?"
    ));
    table.push_str(&"-".repeat(120));
    table.push('\n');
    for r in &sensitivity {
        table.push_str(&format!(
            "{:<6} {:<44} {:>10} | {:>8.1} | {:>9.1} | {:>9.1} | {:>10.0} | {:>7}\n",
            r.B,
            r.label,
            r.total_physical_qubits,
            r.runtime_hours,
            r.runtime_hours_compiled_128,
            r.runtime_hours_compiled_256,
            r.qubit_days_compiled_128,
            if r.sub_1m_phys { "YES" } else { "NO (>1M)" }
        ));
    }
    table.push_str(&format!("\nNOTE: 905,240 phys = conditional_zero_routing_baseline_only (+20% routing = 1,086,288 > 1M)"));
    table.push_str(&format!("\nNOTE: Single-base 256-RNS Toffolis = {:.0} (2x 128-base, for M>N^2). Dual-base Bajard/Montgomery can halve this.", rns_single_base_256_toffolis));
    table.push_str(&format!(
        "\nNOTE: Compiled Cuccaro-Barenco 17-bit arithmetic ({:.0} CCX/ch vs {:.0} analytical = {:.3}x): 128-RNS = {:.3e} Toffolis ({:.1}h @ 1 factory), 256-RNS = {:.3e} Toffolis ({:.1}h @ 1 factory).",
        compiled_ccx_per_ch,
        analytical_ccx_per_ch,
        compiled_vs_analytical_ratio,
        compiled_128_rns_toffolis,
        (compiled_128_rns_toffolis * 23e-6) / 3600.0,
        compiled_256_rns_toffolis,
        (compiled_256_rns_toffolis * 23e-6) / 3600.0,
    ));

    FTQCAuditResult {
        total_toffolis,
        rns_single_base_256_toffolis,
        compiled_128_rns_toffolis,
        compiled_256_rns_toffolis,
        compiled_vs_analytical_ratio,
        base_compute_mem_phys: base_phys,
        literature,
        sensitivity,
        comparison_table: table,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_match_baseline_and_routing_overflow() {
        let res = run_ftqc_audit();
        // B=12 baseline: Cultivation x1, +0% route -> 905,240 phys, ~65.75h
        let baseline = res.sensitivity.iter().find(|r| r.B == 12 && r.label.contains("Cultivation") && r.label.contains("x1") && r.label.contains("+0%")).expect("baseline row");
        assert_eq!(baseline.total_physical_qubits, 905_240);
        assert!((baseline.runtime_hours - 65.75).abs() < 0.3);
        assert!((baseline.runtime_hours_compiled_128 - 176.46).abs() < 0.6);
        assert!((baseline.runtime_hours_compiled_256 - 352.92).abs() < 1.2);
        assert!(baseline.sub_1m_phys);

        // +20% routing pushes >1M
        let routed = res.sensitivity.iter().find(|r| r.B == 12 && r.label.contains("Cultivation") && r.label.contains("x1") && r.label.contains("+20%")).expect("routed row");
        assert!(!routed.sub_1m_phys);
        assert_eq!(routed.total_physical_qubits, 1_086_288);
    }

    #[test]
    fn test_precision_adjusted_rows_present() {
        let res = run_ftqc_audit();
        let b22_rows: Vec<&SensitivityRow> = res.sensitivity.iter().filter(|r| r.B == 22).collect();
        assert!(!b22_rows.is_empty(), "Must have B=22 rows");
        let b24_rows: Vec<&SensitivityRow> = res.sensitivity.iter().filter(|r| r.B == 24).collect();
        assert!(!b24_rows.is_empty(), "Must have B=24 rows");

        let b22_baseline = b22_rows.iter().find(|r| r.label.contains("Cultivation") && r.label.contains("x1") && r.label.contains("+0%")).expect("B=22 baseline");
        assert!((b22_baseline.runtime_hours - 120.5).abs() < 5.0, "B=22 runtime ~120.5h, got {}", b22_baseline.runtime_hours);
    }

    #[test]
    fn test_rns_256_toffolis_present() {
        let res = run_ftqc_audit();
        // Single-base 256-RNS toffolis = 2x base
        assert!((res.rns_single_base_256_toffolis - 2.0 * res.total_toffolis).abs() < 1.0);
        // Validated compiled arithmetic recalculation (6,205 CCX/ch = 2.6838x analytical 2,312)
        assert!((res.compiled_vs_analytical_ratio - 6205.0 / 2312.0).abs() < 1e-6);
        assert!((res.compiled_256_rns_toffolis - 2.0 * res.compiled_128_rns_toffolis).abs() < 1.0);
        eprintln!("256-RNS Toffolis: {:.0} analytical, {:.3e} compiled (ratio {:.3}x)",
            res.rns_single_base_256_toffolis, res.compiled_256_rns_toffolis, res.compiled_vs_analytical_ratio);
    }
}