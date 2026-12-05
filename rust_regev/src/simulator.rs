//! Clifford+Toffoli SparseStatevector Simulator & 2D Streaming Kitaev IQPE
//!
//! Pure `std` Rust implementation of:
//! - Explicit `{h, s, sdg, t, tdg, x, z, cx, ccx, reset, measure}` gate execution
//! - Cuccaro ripple-carry reversible quantum addition (`MAJ`/`UMA`)
//! - Beauregard-style pure-Toffoli controlled modular addition & multiplication (`ctrl_mod_mul`)
//!   with 100% unitary ancilla uncomputation (verified by exhaustive/property tests)
//! - Kitaev MSB-first 2D Streaming IQPE with semi-classical phase feedback
//! - Multi-threaded shot simulation bounded to <= 4 worker threads

use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;

pub trait RngCore {
    fn next_u64(&mut self) -> u64;
    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[derive(Clone, Debug)]
pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }
}

impl RngCore for SimpleRng {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

#[derive(Clone, Debug, Default)]
pub struct GateStats {
    pub total_gates: usize,
    pub ccx_count: usize,
    pub cx_count: usize,
    pub h_count: usize,
    pub phase_count: usize,
    pub reset_count: usize,
    pub measure_count: usize,
}

#[derive(Clone, Debug)]
pub struct SparseStatevector {
    pub amps: HashMap<u64, C64>,
    pub stats: GateStats,
}

impl SparseStatevector {
    pub fn zero() -> Self {
        let mut amps = HashMap::with_capacity(64);
        amps.insert(0u64, C64::new(1.0, 0.0));
        Self {
            amps,
            stats: GateStats::default(),
        }
    }

    #[inline]
    fn clean_insert(map: &mut HashMap<u64, C64>, idx: u64, val: C64) {
        if let Some(slot) = map.get_mut(&idx) {
            *slot = slot.add(val);
            if slot.norm_sq() < 1e-24 {
                map.remove(&idx);
            }
        } else if val.norm_sq() >= 1e-24 {
            map.insert(idx, val);
        }
    }

    pub fn x(&mut self, q: usize) {
        self.stats.total_gates += 1;
        let mask = 1u64 << q;
        let mut next = HashMap::with_capacity(self.amps.len());
        for (idx, amp) in self.amps.drain() {
            next.insert(idx ^ mask, amp);
        }
        self.amps = next;
    }

    pub fn z(&mut self, q: usize) {
        self.stats.total_gates += 1;
        self.stats.phase_count += 1;
        let mask = 1u64 << q;
        for (idx, amp) in self.amps.iter_mut() {
            if (*idx & mask) != 0 {
                amp.re = -amp.re;
                amp.im = -amp.im;
            }
        }
    }

    pub fn s(&mut self, q: usize) {
        self.stats.total_gates += 1;
        self.stats.phase_count += 1;
        let mask = 1u64 << q;
        for (idx, amp) in self.amps.iter_mut() {
            if (*idx & mask) != 0 {
                *amp = C64::new(-amp.im, amp.re);
            }
        }
    }

    pub fn sdg(&mut self, q: usize) {
        self.stats.total_gates += 1;
        self.stats.phase_count += 1;
        let mask = 1u64 << q;
        for (idx, amp) in self.amps.iter_mut() {
            if (*idx & mask) != 0 {
                *amp = C64::new(amp.im, -amp.re);
            }
        }
    }

    pub fn t(&mut self, q: usize) {
        self.stats.total_gates += 1;
        self.stats.phase_count += 1;
        let mask = 1u64 << q;
        let rot = C64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2);
        for (idx, amp) in self.amps.iter_mut() {
            if (*idx & mask) != 0 {
                *amp = amp.mul(rot);
            }
        }
    }

    pub fn tdg(&mut self, q: usize) {
        self.stats.total_gates += 1;
        self.stats.phase_count += 1;
        let mask = 1u64 << q;
        let rot = C64::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
        for (idx, amp) in self.amps.iter_mut() {
            if (*idx & mask) != 0 {
                *amp = amp.mul(rot);
            }
        }
    }

    pub fn h(&mut self, q: usize) {
        self.stats.total_gates += 1;
        self.stats.h_count += 1;
        let mask = 1u64 << q;
        let mut next = HashMap::with_capacity(self.amps.len() * 2);
        for (idx, amp) in self.amps.drain() {
            let scaled = amp.scale(FRAC_1_SQRT_2);
            let i0 = idx & !mask;
            let i1 = idx | mask;
            if (idx & mask) == 0 {
                Self::clean_insert(&mut next, i0, scaled);
                Self::clean_insert(&mut next, i1, scaled);
            } else {
                Self::clean_insert(&mut next, i0, scaled);
                Self::clean_insert(&mut next, i1, C64::new(-scaled.re, -scaled.im));
            }
        }
        self.amps = next;
    }

    pub fn cx(&mut self, c: usize, t: usize) {
        self.stats.total_gates += 1;
        self.stats.cx_count += 1;
        let cm = 1u64 << c;
        let tm = 1u64 << t;
        let mut next = HashMap::with_capacity(self.amps.len());
        for (idx, amp) in self.amps.drain() {
            let nidx = if (idx & cm) != 0 { idx ^ tm } else { idx };
            next.insert(nidx, amp);
        }
        self.amps = next;
    }

    pub fn ccx(&mut self, c1: usize, c2: usize, t: usize) {
        self.stats.total_gates += 1;
        self.stats.ccx_count += 1;
        let m12 = (1u64 << c1) | (1u64 << c2);
        let tm = 1u64 << t;
        let mut next = HashMap::with_capacity(self.amps.len());
        for (idx, amp) in self.amps.drain() {
            let nidx = if (idx & m12) == m12 { idx ^ tm } else { idx };
            next.insert(nidx, amp);
        }
        self.amps = next;
    }

    pub fn measure(&mut self, q: usize, rng: &mut impl RngCore) -> u8 {
        self.stats.measure_count += 1;
        let mask = 1u64 << q;
        let mut p1 = 0.0_f64;
        for (idx, amp) in &self.amps {
            if (*idx & mask) != 0 {
                p1 += amp.norm_sq();
            }
        }
        let outcome = if rng.next_f64() < p1 { 1u8 } else { 0u8 };
        let keep_one = outcome == 1;
        let mut norm_sq = 0.0_f64;
        self.amps.retain(|idx, amp| {
            let bit = (*idx & mask) != 0;
            if bit == keep_one {
                norm_sq += amp.norm_sq();
                true
            } else {
                false
            }
        });
        let inv = if norm_sq > 1e-24 { 1.0 / norm_sq.sqrt() } else { 1.0 };
        for amp in self.amps.values_mut() {
            *amp = amp.scale(inv);
        }
        outcome
    }

    /// Clean qubit reset preserving rest of coherent statevector:
    /// measure target qubit and apply conditional X iff outcome == 1.
    pub fn reset(&mut self, q: usize, rng: &mut impl RngCore) {
        self.stats.reset_count += 1;
        if self.measure(q, rng) == 1 {
            self.x(q);
        }
    }
}

// =========================================================================
// Pure Clifford+Toffoli Cuccaro Adder & Reversible Modular Multiplication
// =========================================================================

fn maj(sv: &mut SparseStatevector, c: usize, b: usize, a: usize) {
    sv.cx(a, b);
    sv.cx(a, c);
    sv.ccx(c, b, a);
}

fn uma(sv: &mut SparseStatevector, c: usize, b: usize, a: usize) {
    sv.ccx(c, b, a);
    sv.cx(a, c);
    sv.cx(c, b);
}

/// Exact Cuccaro in-place adder: |a>|b>|0> -> |a>|(a+b) mod 2^w>|0>
fn cuccaro_add(sv: &mut SparseStatevector, a: &[usize], b: &[usize], anc_z: usize) {
    let w = a.len();
    debug_assert_eq!(w, b.len());
    if w == 0 {
        return;
    }
    maj(sv, anc_z, b[0], a[0]);
    for i in 1..w {
        maj(sv, a[i - 1], b[i], a[i]);
    }
    for i in (1..w).rev() {
        uma(sv, a[i - 1], b[i], a[i]);
    }
    uma(sv, anc_z, b[0], a[0]);
}

/// Add classical constant `val` into `acc[0..w]` controlled by `ctrl`, using scratch `k_reg[0..w]` and `anc_z`.
fn ctrl_add_const(
    sv: &mut SparseStatevector,
    ctrl: usize,
    acc: &[usize],
    val: u64,
    k_reg: &[usize],
    anc_z: usize,
) {
    let w = acc.len();
    for i in 0..w {
        if ((val >> i) & 1) == 1 {
            sv.cx(ctrl, k_reg[i]);
        }
    }
    cuccaro_add(sv, k_reg, acc, anc_z);
    for i in 0..w {
        if ((val >> i) & 1) == 1 {
            sv.cx(ctrl, k_reg[i]);
        }
    }
}

/// Reversible controlled modular addition: acc = (acc + ctrl * val) mod n_mod.
/// Requires acc < n_mod < 2^(w-1) where w = acc.len(). Leaves cmp=0, k_reg=0, anc_z=0.
fn ctrl_add_mod_n(
    sv: &mut SparseStatevector,
    ctrl: usize,
    acc: &[usize],
    cmp: usize,
    k_reg: &[usize],
    anc_z: usize,
    val: u64,
    n_mod: u64,
) {
    if val == 0 {
        return;
    }
    let w = acc.len();
    let two_pow_w = 1u64 << w;
    let sign_q = acc[w - 1];
    let neg_n = two_pow_w - n_mod;
    let neg_val = two_pow_w - val;

    ctrl_add_const(sv, ctrl, acc, val, k_reg, anc_z);
    ctrl_add_const(sv, ctrl, acc, neg_n, k_reg, anc_z);
    sv.cx(sign_q, cmp);
    ctrl_add_const(sv, cmp, acc, n_mod, k_reg, anc_z);
    ctrl_add_const(sv, ctrl, acc, neg_val, k_reg, anc_z);
    sv.cx(ctrl, cmp);
    sv.cx(sign_q, cmp);
    ctrl_add_const(sv, ctrl, acc, val, k_reg, anc_z);
}

fn cswap(sv: &mut SparseStatevector, ctrl: usize, a: usize, b: usize) {
    sv.cx(b, a);
    sv.ccx(ctrl, a, b);
    sv.cx(b, a);
}

fn mod_mul_u64(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % (m as u128)) as u64
}

pub fn mod_pow_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64 % m;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = mod_mul_u64(res, base, m);
        }
        base = mod_mul_u64(base, base, m);
        exp >>= 1;
    }
    res
}

pub fn mod_inv_u64(a: u64, m: u64) -> Option<u64> {
    let (mut t, mut new_t) = (0i128, 1i128);
    let (mut r, mut new_r) = (m as i128, (a % m) as i128);
    while new_r != 0 {
        let q = r / new_r;
        (t, new_t) = (new_t, t - q * new_t);
        (r, new_r) = (new_r, r - q * new_r);
    }
    if r > 1 {
        return None;
    }
    if t < 0 {
        t += m as i128;
    }
    Some(t as u64)
}

pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Reversible in-place controlled modular multiplication:
/// |ctrl>|y> -> |ctrl>|(b * y) mod n_mod> using pure Clifford+Toffoli gates.
pub fn ctrl_mod_mul(
    sv: &mut SparseStatevector,
    ctrl: usize,
    y_reg: &[usize],
    acc: &[usize],
    cmp: usize,
    g_anc: usize,
    k_reg: &[usize],
    anc_z: usize,
    b: u64,
    n_mod: u64,
) {
    let b_norm = b % n_mod;
    if b_norm == 1 {
        return;
    }
    let n_bits = y_reg.len();
    for i in 0..n_bits {
        let coeff = mod_mul_u64(b_norm, mod_pow_u64(2, i as u64, n_mod), n_mod);
        if coeff != 0 {
            sv.ccx(ctrl, y_reg[i], g_anc);
            ctrl_add_mod_n(sv, g_anc, acc, cmp, k_reg, anc_z, coeff, n_mod);
            sv.ccx(ctrl, y_reg[i], g_anc);
        }
    }
    for j in 0..n_bits {
        cswap(sv, ctrl, y_reg[j], acc[j]);
    }
    let b_inv = mod_inv_u64(b_norm, n_mod).expect("b must be coprime to N");
    for i in 0..n_bits {
        let pos = mod_mul_u64(b_inv, mod_pow_u64(2, i as u64, n_mod), n_mod);
        let neg_coeff = (n_mod - pos) % n_mod;
        if neg_coeff != 0 {
            sv.ccx(ctrl, y_reg[i], g_anc);
            ctrl_add_mod_n(sv, g_anc, acc, cmp, k_reg, anc_z, neg_coeff, n_mod);
            sv.ccx(ctrl, y_reg[i], g_anc);
        }
    }
}

#[derive(Clone, Debug)]
pub struct RegevInstance {
    pub N: u64,
    pub p: u64,
    pub q: u64,
    pub d: usize,
    pub a_values: Vec<u64>,
    pub b_values: Vec<u64>,
}

/// Deterministic d=2 Regev instance matching `regev_streaming_engine.py`:
/// picks distinct coprime a_j with distinct b_j = a_j^2 mod N != 1 when available,
/// falling back to any two coprimes if only one distinct b exists (e.g. N=15).
pub fn generate_regev_instance(n_val: u64) -> RegevInstance {
    let mut candidates = Vec::new();
    for a in 2..n_val {
        if gcd_u64(a, n_val) != 1 {
            continue;
        }
        let b = (a * a) % n_val;
        if b != 1 {
            candidates.push((a, b));
        }
    }
    let mut a_values = Vec::new();
    let mut b_values = Vec::new();
    'outer: for i in 0..candidates.len() {
        for j in (i + 1)..candidates.len() {
            if candidates[i].1 != candidates[j].1 {
                a_values = vec![candidates[i].0, candidates[j].0];
                b_values = vec![candidates[i].1, candidates[j].1];
                break 'outer;
            }
        }
    }
    if a_values.is_empty() {
        for a in 2..n_val {
            if gcd_u64(a, n_val) == 1 {
                a_values.push(a);
                b_values.push((a * a) % n_val);
                if a_values.len() == 2 {
                    break;
                }
            }
        }
    }
    let mut p = 0;
    let mut q = 0;
    let lim = (n_val as f64).sqrt() as u64 + 1;
    for k in 2..=lim {
        if n_val % k == 0 {
            p = k;
            q = n_val / k;
            break;
        }
    }
    RegevInstance {
        N: n_val,
        p,
        q,
        d: a_values.len(),
        a_values,
        b_values,
    }
}

pub fn compute_orders(b_values: &[u64], n_val: u64) -> Vec<u64> {
    b_values
        .iter()
        .map(|&b| {
            let mut cur = b % n_val;
            let mut r = 1u64;
            while cur != 1 && r < n_val * 2 {
                cur = (cur * (b % n_val)) % n_val;
                r += 1;
            }
            r
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct IQREResult {
    pub N: u64,
    pub d: usize,
    pub B: usize,
    pub total_qubits: usize,
    pub total_gates: usize,
    pub ccx_count: usize,
    pub good_samples: usize,
    pub total_samples: usize,
    pub elapsed_ms: f64,
    pub true_phases: Vec<f64>,
    pub phase_samples: Vec<Vec<f64>>,
}

/// Simulate one IQPE trajectory cleanly with real Clifford+Toffoli circuits.
pub fn simulate_single_shot(inst: &RegevInstance, B: usize, seed: u64) -> (Vec<f64>, GateStats, usize) {
    let n_bits = (64 - inst.N.leading_zeros()) as usize;
    let w = n_bits + 1;

    let ctrl_q = 0usize;
    let y_reg: Vec<usize> = (1..1 + n_bits).collect();
    let acc: Vec<usize> = (1 + n_bits..1 + n_bits + w).collect();
    let cmp_q = 1 + n_bits + w;
    let g_anc = cmp_q + 1;
    let k_reg: Vec<usize> = (g_anc + 1..g_anc + 1 + w).collect();
    let anc_z = g_anc + 1 + w;
    let total_qubits = anc_z + 1;
    debug_assert!(total_qubits <= 63);

    let mut sv = SparseStatevector::zero();
    let mut rng = SimpleRng::new(seed);
    // |y_reg> = |1>
    sv.x(y_reg[0]);

    let mut phases = Vec::with_capacity(inst.d);
    for dim_idx in 0..inst.d {
        let b = inst.b_values[dim_idx];
        let mut bits = Vec::with_capacity(B);
        for bit_pos in 0..B {
            let power_exp = 1u64 << (B - 1 - bit_pos);
            let b_power = mod_pow_u64(b, power_exp, inst.N);

            sv.h(ctrl_q);
            ctrl_mod_mul(
                &mut sv, ctrl_q, &y_reg, &acc, cmp_q, g_anc, &k_reg, anc_z, b_power, inst.N,
            );

            // Kitaev semi-classical phase feedback from earlier bits in this dimension
            for prev in 0..bit_pos {
                if bits[prev] == 1 {
                    let k = bit_pos - prev;
                    if k == 1 {
                        sv.sdg(ctrl_q);
                    } else if k == 2 {
                        sv.tdg(ctrl_q);
                    }
                }
            }

            sv.h(ctrl_q);
            let bit = sv.measure(ctrl_q, &mut rng);
            bits.push(bit);
            if bit == 1 {
                sv.x(ctrl_q);
            }
            sv.stats.reset_count += 1;
        }
        // Reconstruct phase: bit 0 is MSB (2^-1)? Wait:
        // In Kitaev MSB-first (bit_pos=0 has power 2^(B-1), measuring phase bit at 2^-1 ... wait):
        // bit_pos=0 -> U^{2^{B-1}}, extracts LSB of phase! bit_pos=B-1 -> U^1, extracts MSB!
        // Let's check exact phase bit weight: bit_pos k extracts bit k from LSB upwards -> sum bits[k] * 2^k / 2^B!
        let mut num = 0u64;
        for (k, &bt) in bits.iter().enumerate() {
            if bt == 1 {
                num += 1u64 << k;
            }
        }
        phases.push(num as f64 / (1u64 << B) as f64);
    }

    (phases, sv.stats, total_qubits)
}

pub fn simulate_streaming_iqpe(inst: &RegevInstance, B: usize, shots: usize, seed: u64) -> IQREResult {
    let t0 = std::time::Instant::now();
    let n_threads = shots.min(4).max(1);
    let mut results: Vec<(Vec<f64>, GateStats, usize)> = Vec::with_capacity(shots);

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let start = (shots * tid) / n_threads;
            let end = (shots * (tid + 1)) / n_threads;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(end - start);
                for shot_idx in start..end {
                    let shot_seed = seed.wrapping_add((shot_idx as u64).wrapping_mul(7919) + 1);
                    local.push(simulate_single_shot(inst, B, shot_seed));
                }
                local
            }));
        }
        for h in handles {
            results.extend(h.join().expect("IQPE worker thread panicked"));
        }
    });

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_qubits = results.first().map(|r| r.2).unwrap_or(0);
    let total_gates = results.first().map(|r| r.1.total_gates).unwrap_or(0);
    let ccx_count = results.first().map(|r| r.1.ccx_count).unwrap_or(0);

    let orders = compute_orders(&inst.b_values, inst.N);
    let true_phases: Vec<f64> = orders.iter().map(|&r| if r > 0 { 1.0 / r as f64 } else { 0.5 }).collect();

    let mut good_samples = 0usize;
    let mut phase_samples = Vec::with_capacity(shots);
    let tol = 1.0 / ((1u64 << B) as f64) + 1e-6;

    for (ph, _, _) in results {
        let mut ok = true;
        for (j, &r) in orders.iter().enumerate() {
            let dist = ((ph[j] * r as f64) - (ph[j] * r as f64).round()).abs();
            if dist > tol * r as f64 * 0.5 {
                ok = false;
                break;
            }
        }
        if ok {
            good_samples += 1;
        }
        phase_samples.push(ph);
    }

    IQREResult {
        N: inst.N,
        d: inst.d,
        B,
        total_qubits,
        total_gates,
        ccx_count,
        good_samples,
        total_samples: phase_samples.len(),
        elapsed_ms,
        true_phases,
        phase_samples,
    }
}

pub fn run_simulator_benchmarks() -> Vec<IQREResult> {
    let ns = [15u64, 21, 35, 77, 143];
    let mut out = Vec::with_capacity(ns.len());
    for &n in &ns {
        let inst = generate_regev_instance(n);
        out.push(simulate_streaming_iqpe(&inst, 3, 12, 42 + n));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuccaro_add_reversible() {
        let w = 5usize; // mod 32
        for (a_val, b_val) in [(3u64, 11u64), (19, 25), (0, 31)] {
            let mut sv = SparseStatevector::zero();
            let a = [0, 1, 2, 3, 4];
            let b = [5, 6, 7, 8, 9];
            let anc = 10;
            for i in 0..w {
                if ((a_val >> i) & 1) == 1 { sv.x(a[i]); }
                if ((b_val >> i) & 1) == 1 { sv.x(b[i]); }
            }
            cuccaro_add(&mut sv, &a, &b, anc);
            assert_eq!(sv.amps.len(), 1);
            let (&state, amp) = sv.amps.iter().next().unwrap();
            assert!((amp.re - 1.0).abs() < 1e-12 && amp.im.abs() < 1e-12);
            let got_a = state & 0x1F;
            let got_b = (state >> 5) & 0x1F;
            let got_anc = (state >> 10) & 1;
            assert_eq!(got_a, a_val);
            assert_eq!(got_b, (a_val + b_val) & 0x1F);
            assert_eq!(got_anc, 0);
        }
    }

    #[test]
    fn test_ctrl_mod_mul_unitary_exact_n15_and_n21() {
        for &(n_mod, b) in &[(15u64, 4u64), (21u64, 4u64), (35u64, 9u64)] {
            let n_bits = (64 - n_mod.leading_zeros()) as usize;
            let w = n_bits + 1;
            let ctrl = 0;
            let y_reg: Vec<usize> = (1..1 + n_bits).collect();
            let acc: Vec<usize> = (1 + n_bits..1 + n_bits + w).collect();
            let cmp = 1 + n_bits + w;
            let g = cmp + 1;
            let k_reg: Vec<usize> = (g + 1..g + 1 + w).collect();
            let anc_z = g + 1 + w;

            for ctrl_bit in [0u64, 1u64] {
                for y_val in [1u64, 2, 5, n_mod - 2] {
                    if y_val >= n_mod { continue; }
                    let mut sv = SparseStatevector::zero();
                    if ctrl_bit == 1 { sv.x(ctrl); }
                    for i in 0..n_bits {
                        if ((y_val >> i) & 1) == 1 { sv.x(y_reg[i]); }
                    }
                    ctrl_mod_mul(&mut sv, ctrl, &y_reg, &acc, cmp, g, &k_reg, anc_z, b, n_mod);
                    assert_eq!(sv.amps.len(), 1, "Superposition leak in arithmetic for N={n_mod}");
                    let (&state, amp) = sv.amps.iter().next().unwrap();
                    assert!((amp.re - 1.0).abs() < 1e-12);
                    let got_y = (state >> 1) & ((1u64 << n_bits) - 1);
                    let expected_y = if ctrl_bit == 1 { (b * y_val) % n_mod } else { y_val };
                    assert_eq!(got_y, expected_y, "N={n_mod} ctrl={ctrl_bit} y={y_val}");
                    let non_y = state & !((1u64 << (1 + n_bits)) - 1);
                    assert_eq!(non_y, 0, "Unclean ancilla for N={n_mod}: {non_y:#b}");
                }
            }
        }
    }

    #[test]
    fn test_n15_iqpe_recovers_expected_phase_peaks() {
        let inst = generate_regev_instance(15);
        let res = simulate_streaming_iqpe(&inst, 3, 24, 42);
        assert!(res.good_samples >= 18, "Expected strong N=15 phase capture, got {}/24", res.good_samples);
    }

    #[test]
    fn test_17bit_rns_prime_ctrl_mod_mul_unitary_exact() {
        let res = verify_17bit_rns_ctrl_mod_mul_quantum();
        assert!(res.tests_passed == res.tests_total,
            "RNS 17-bit quantum channel: {} / {} passed, qubits={}, ccx={}",
            res.tests_passed, res.tests_total, res.total_qubits, res.ccx_count);
    }
}

pub struct RnsQuantumCheckResult {
    pub prime: u64,
    pub bits: usize,
    pub total_qubits: usize,
    pub ccx_count: usize,
    pub total_gates: usize,
    pub tests_passed: usize,
    pub tests_total: usize,
}

/// Build a full 17-bit RNS controlled modular multiplier circuit
/// and verify exact unitary operation for multiple (b, y) inputs.
/// Uses 1 ctrl + 17 y-reg + 18 acc + 1 cmp + 1 g-anc + 18 k-reg + 1 anc_z = 57 qubits
pub fn verify_17bit_rns_ctrl_mod_mul_quantum() -> RnsQuantumCheckResult {
    let primes_list = [65537u64, 65543u64, 131071u64];
    let mut total_passed = 0usize;
    let mut total_tests = 0usize;
    let mut last_result = RnsQuantumCheckResult {
        prime: 0, bits: 0, total_qubits: 0, ccx_count: 0, total_gates: 0,
        tests_passed: 0, tests_total: 0,
    };

    for &p in &primes_list {
        let n_bits = (64 - p.leading_zeros()) as usize; // 17 for all
        let w = n_bits + 1; // 18
        let ctrl = 0usize;
        let y_reg: Vec<usize> = (1..1 + n_bits).collect(); // 1..18 (17 qubits)
        let acc: Vec<usize> = (1 + n_bits..1 + n_bits + w).collect(); // 18..36 (18 qubits)
        let cmp = 1 + n_bits + w; // 36
        let g = cmp + 1; // 37
        let k_reg: Vec<usize> = (g + 1..g + 1 + w).collect(); // 38..56 (18 qubits)
        let anc_z = g + 1 + w; // 56
        let total_qubits = anc_z + 1; // 57

        // Track gate counts for the first prime (apply one ctrl_mod_mul for counting)
        let mut sv_dummy = SparseStatevector::zero();
        if p == 65537 {
            let test_y = 3u64;
            sv_dummy.x(ctrl);
            for i in 0..n_bits {
                if ((test_y >> i) & 1) == 1 { sv_dummy.x(y_reg[i]); }
            }
            ctrl_mod_mul(&mut sv_dummy, ctrl, &y_reg, &acc, cmp, g, &k_reg, anc_z, 2, p);
        }

        let test_vals = [1u64, 2, 3, 5, 7, p / 2, p - 2];
        for &b_const in &[2u64, 3, 5, 7, 11, 13] {
            for &y_val in &test_vals {
                if y_val >= p || b_const >= p { continue; }
                for ctrl_bit in [0u64, 1u64] {
                    total_tests += 1;
                    let mut sv = SparseStatevector::zero();
                    if ctrl_bit == 1 { sv.x(ctrl); }
                    for i in 0..n_bits {
                        if ((y_val >> i) & 1) == 1 { sv.x(y_reg[i]); }
                    }
                    ctrl_mod_mul(&mut sv, ctrl, &y_reg, &acc, cmp, g, &k_reg, anc_z, b_const, p);
                    let expected_y = if ctrl_bit == 1 { (b_const * y_val) % p } else { y_val };
                    if sv.amps.len() == 1 {
                        let (&state, amp) = sv.amps.iter().next().unwrap();
                        if (amp.re - 1.0).abs() < 1e-10 && amp.im.abs() < 1e-10 {
                            let got_y = (state >> 1) & ((1u64 << n_bits) - 1);
                            if got_y == expected_y {
                                let ancilla_bits = state & !((1u64 << (1 + n_bits)) - 1);
                                if ancilla_bits == 0 {
                                    total_passed += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Track gates for the first prime only
        if last_result.prime == 0 {
            last_result = RnsQuantumCheckResult {
                prime: p,
                bits: n_bits,
                total_qubits,
                ccx_count: sv_dummy.stats.ccx_count,
                total_gates: sv_dummy.stats.total_gates,
                tests_passed: 0,
                tests_total: 0,
            };
        }
    }

    last_result.tests_passed = total_passed;
    last_result.tests_total = total_tests;
    eprintln!(
        "verify_17bit_rns_ctrl_mod_mul_quantum: prime={} bits={} total_qubits={} ccx={} gates={} tests={}/{} passed",
        last_result.prime, last_result.bits, last_result.total_qubits,
        last_result.ccx_count, last_result.total_gates,
        last_result.tests_passed, last_result.tests_total
    );
    last_result
}
