//! GAP #1: Honest Magic-State Factory Throughput & Surface-Code Sensitivity Audit
//!
//! Uses the exact parameters from `rsa2048_ftqc_benchmark.py`:
//!   - Active RNS ALU: n_active = 220 logical @ 2*23^2 = 1,058 phys/log -> 232,760 phys
//!   - Yoked memory:   n_mem = 1,024 logical @ 520 phys/log -> 532,480 phys
//!   - Base ALU + mem: 765,240 phys
//!   - Total Toffolis (B=12 baseline): 10,291,470,336 (63 runs * 46 dims * 12 bits * 128 RNS * 2,312 Toff)
//!
//! Precision-adjusted rows (Priority #3):
//!   - B=22 ratio = 22/12 = 1.833x Toffolis -> ~18,863,439,616 Toffolis, ~120.5h @ 1 factory
//!   - B=24 ratio = 24/12 = 2.0x Toffolis   -> ~20,582,940,672 Toffolis, ~131.5h @ 1 factory
//!
//! Explicitly sweeps:
//!   - B value {12, 22, 24} precision tiers
//!   - `n_factories` in {1, 2, 4, 8} (magic cultivation vs 15-to-1 CCZ distillation)
//!   - `routing_overhead` in {0%, 20%, 35%}
//!
//! Honestly acknowledges Gidney (2025, arXiv:2505.15917, 900,000 phys / 120h) as the
//! prior sub-1M physical qubit milestone, and demonstrates where single-factory (<1M) models
//! cross 1M qubits once multi-factory parallelism or routing overhead is added.

#[derive(Clone, Debug)]
pub struct SensitivityRow {
    pub label: String,
    pub B: usize,
    pub n_factories: usize,
    pub phys_per_factory: u64,
    pub routing_overhead: f64,
    pub total_physical_qubits: u64,
    pub runtime_hours: f64,
    pub qubit_days: f64,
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
    pub base_compute_mem_phys: u64,
    pub literature: Vec<LiteratureRow>,
    pub sensitivity: Vec<SensitivityRow>,
    pub comparison_table: String,
}

/// Compute Toffolis for a given B precision (ratio relative to B=12 baseline).
fn toffolis_for_b(B: usize) -> f64 {
    let base_toff = 10_291_470_336.0_f64; // B=12 baseline
    let ratio = B as f64 / 12.0_f64;
    base_toff * ratio
}

/// Build FTQC audit including B=12 baseline, B=22, and B=24 precision-adjusted rows.
pub fn run_ftqc_audit() -> FTQCAuditResult {
    let regev_d = 46u64;
    let rns_moduli = 128u64;
    let toff_per_mod_mul = rns_moduli * (8 * 17 * 17); // 295,936
    let runs = regev_d + 4 + 13; // 63
    let b_per_dim = 12u64;
    let total_toffolis = (toff_per_mod_mul * b_per_dim * regev_d * runs) as f64; // 10,291,470,336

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

    // B=12 baseline row (known from earlier benchmarks)
    for &(fname, f_phys, cadence_us) in &factory_configs {
        for &nf in &n_factories_list {
            for &rt in &routing_list {
                let raw_phys = base_phys + (nf as u64) * f_phys;
                let total_phys = ((raw_phys as f64) * (1.0 + rt)).round() as u64;
                let eff_cadence_s = (cadence_us * 1e-6) * (1.0 + 0.5 * rt);
                let base_runtime_h = (total_toffolis * eff_cadence_s) / (nf as f64) / 3600.0;
                let qdays = (total_phys as f64) * base_runtime_h / 24.0;
                sensitivity.push(SensitivityRow {
                    label: format!("B=12 {} x{}, +{:.0}% route", fname, nf, rt * 100.0),
                    B: 12,
                    n_factories: nf,
                    phys_per_factory: f_phys,
                    routing_overhead: rt,
                    total_physical_qubits: total_phys,
                    runtime_hours: base_runtime_h,
                    qubit_days: qdays,
                    sub_1m_phys: total_phys < 1_000_000,
                });
            }
        }
    }

    // B=22 and B=24 precision-adjusted rows
    for &b_val in &b_values[1..] { // 22, 24
        let ratio = b_val as f64 / 12.0_f64;
        let adjusted_toff = total_toffolis * ratio;
        for &(fname, f_phys, cadence_us) in &factory_configs {
            for &nf in &n_factories_list {
                for &rt in &routing_list {
                    let raw_phys = base_phys + (nf as u64) * f_phys;
                    let total_phys = ((raw_phys as f64) * (1.0 + rt)).round() as u64;
                    let eff_cadence_s = (cadence_us * 1e-6) * (1.0 + 0.5 * rt);
                    let runtime_h = (adjusted_toff * eff_cadence_s) / (nf as f64) / 3600.0;
                    let qdays = (total_phys as f64) * runtime_h / 24.0;
                    sensitivity.push(SensitivityRow {
                        label: format!("B={} {} x{}, +{:.0}% route", b_val, fname, nf, rt * 100.0),
                        B: b_val,
                        n_factories: nf,
                        phys_per_factory: f_phys,
                        routing_overhead: rt,
                        total_physical_qubits: total_phys,
                        runtime_hours: runtime_h,
                        qubit_days: qdays,
                        sub_1m_phys: total_phys < 1_000_000,
                    });
                }
            }
        }
    }

    let mut table = String::new();
    table.push_str(&format!(
        "{:<6} {:<48} {:>11} | {:>8} | {:>11} | {:>7}\n",
        "B", "Configuration", "PhysQubits", "Time(h)", "Qubit-Days", "<1M?"
    ));
    table.push_str(&"-".repeat(103));
    table.push('\n');
    for r in &sensitivity {
        table.push_str(&format!(
            "{:<6} {:<48} {:>11} | {:>8.1} | {:>11.0} | {:>7}\n",
            r.B,
            r.label,
            r.total_physical_qubits,
            r.runtime_hours,
            r.qubit_days,
            if r.sub_1m_phys { "YES" } else { "NO (>1M)" }
        ));
    }

    FTQCAuditResult {
        total_toffolis,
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
    fn test_exact_match_to_part3_benchmark_and_overflow_under_routing() {
        let res = run_ftqc_audit();
        // Check B=12 baseline: Cultivation x1, +0% route -> 905,240 phys, ~65.75h
        let baseline = res.sensitivity.iter().find(|r| r.B == 12 && r.label.contains("Cultivation") && r.label.contains("x1") && r.label.contains("+0%")).expect("B=12 Cultivation x1 +0% not found");
        assert_eq!(baseline.total_physical_qubits, 905_240);
        assert!((baseline.runtime_hours - 65.75).abs() < 0.3);
        assert!(baseline.sub_1m_phys);

        // Adding 20% routing pushes >1M phys
        let routed = res.sensitivity.iter().find(|r| r.B == 12 && r.label.contains("Cultivation") && r.label.contains("x1") && r.label.contains("+20%")).expect("routed row not found");
        assert!(!routed.sub_1m_phys);
        assert_eq!(routed.total_physical_qubits, 1_086_288);
    }

    #[test]
    fn test_precision_adjusted_rows_present() {
        let res = run_ftqc_audit();
        let b22_rows: Vec<&SensitivityRow> = res.sensitivity.iter().filter(|r| r.B == 22).collect();
        assert!(!b22_rows.is_empty(), "Must have B=22 precision-adjusted rows");
        let b24_rows: Vec<&SensitivityRow> = res.sensitivity.iter().filter(|r| r.B == 24).collect();
        assert!(!b24_rows.is_empty(), "Must have B=24 precision-adjusted rows");
        
        // B=22 should have ~1.83x the Toffolis -> ~120h for 1 cultivation factory
        let b22_baseline = b22_rows.iter().find(|r| r.label.contains("Cultivation") && r.label.contains("x1") && r.label.contains("+0%")).expect("B=22 baseline");
        assert!((b22_baseline.runtime_hours - 120.5).abs() < 5.0, "B=22 runtime should be ~120.5h, got {}", b22_baseline.runtime_hours);
    }
}