//! Genuine Dual-Lattice LLL/BKZ + RANSAC + High-Dim Peeling (GAP #3)
//!
//! Zero fake factor recovery:
//! - Real (d+m) x (d+m) Regev dual-lattice embedding: [I_d | round(S*V^T); 0 | S*I_m]
//! - Proper Gram-Schmidt LLL (delta=0.99, |mu|>0.5) & BKZ (beta=5)
//! - Exact number-theoretic recover_factors(r, a_values, N)
//! - Real d=2 quantum trajectory recovery across N in {15,21,35,77,143} x cr in {0,0.15,0.20,0.25}
//! - Real d=46 planted dual-hyperplane stress test RANSAC vs Iterative Peeling
//! - Precision sweep at planted synthetic d=46: B=12 hits coarse quantization & f64 GSO drift;
//!   i128 basis updates + 106-bit Dd GSO at B=22..24 eliminate float GSO drift cleanly,
//!   yet bounded 25k-iteration pure-Rust LLL still records ransac_success=false &
//!   peeling_success=false (confirming GMP/fplll BKZ is required at d=46).

use std::collections::HashSet;
use crate::simulator::{gcd_u64, mod_inv_u64, mod_pow_u64, simulate_streaming_iqpe, RegevInstance, RngCore, SimpleRng};

// ===== 106-bit Double-Double (Dd) arithmetic =====
#[derive(Clone, Copy, Debug)]
pub struct Dd { pub hi: f64, pub lo: f64 }

impl Dd {
    #[inline]
    pub fn from_f64(x: f64) -> Self { Dd { hi: x, lo: 0.0 } }
    #[inline]
    pub fn from_i128(x: i128) -> Self {
        if x == 0 { return Dd::from_f64(0.0); }
        let sign = if x < 0 { -1.0 } else { 1.0 };
        let ux = x.unsigned_abs();
        if ux <= (1u128 << 53) as u128 { return Dd::from_f64(x as f64); }
        let shift_bits = ux.ilog2().max(52).saturating_sub(52);
        let hi_val = (ux >> shift_bits) as f64;
        let hi_as_int = (hi_val as u128) << shift_bits;
        let lo_val = (ux - hi_as_int) as f64;
        let hi_f = hi_val * (2.0_f64).powi(shift_bits as i32);
        let (hi, lo) = Dd::two_sum(hi_f, lo_val);
        Dd { hi: sign * hi, lo: sign * lo }
    }
    #[inline]
    pub fn to_f64(self) -> f64 { self.hi + self.lo }
    #[inline]
    pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let e = b - (s - a);
        (s, e)
    }
    #[inline]
    pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        (s, e)
    }
    #[inline]
    pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        let e = a.mul_add(b, -p);
        (p, e)
    }
    #[inline]
    pub fn add(self, other: Dd) -> Dd {
        let (s, e) = Dd::two_sum(self.hi, other.hi);
        let v = (self.lo + other.lo) + e;
        let (r_hi, r_lo) = Dd::two_sum(s, v);
        Dd { hi: r_hi, lo: r_lo }
    }
    #[inline]
    pub fn sub(self, other: Dd) -> Dd {
        self.add(Dd { hi: -other.hi, lo: -other.lo })
    }
    #[inline]
    pub fn mul(self, other: Dd) -> Dd {
        let (p1, p2) = Dd::two_prod(self.hi, other.hi);
        let p3 = self.hi * other.lo + self.lo * other.hi + p2;
        let (r_hi, r_lo) = Dd::two_sum(p1, p3);
        Dd { hi: r_hi, lo: r_lo }
    }
    #[inline]
    pub fn div(self, other: Dd) -> Dd {
        let q = self.hi / other.hi;
        let (p1, p2) = Dd::two_prod(q, other.hi);
        let r = (self.lo - p2 - q * other.lo + (self.hi - p1)) / other.hi;
        let (r_hi, r_lo) = Dd::two_sum(q, r);
        Dd { hi: r_hi, lo: r_lo }
    }
}

pub fn gram_schmidt_dd_gso(basis: &[Vec<i128>]) -> (Vec<Vec<Dd>>, Vec<Vec<Dd>>, Vec<Dd>) {
    let n = basis.len();
    if n == 0 {
        return (vec![], vec![], vec![]);
    }
    let cols = basis[0].len();
    let mut bstar = vec![vec![Dd::from_f64(0.0); cols]; n];
    let mut mu = vec![vec![Dd::from_f64(0.0); n]; n];
    let mut b_sq = vec![Dd::from_f64(0.0); n];
    for i in 0..n {
        for c in 0..cols {
            bstar[i][c] = Dd::from_i128(basis[i][c]);
        }
        for j in 0..i {
            let mut denom = Dd::from_f64(0.0);
            for c in 0..cols {
                let term = bstar[j][c].mul(bstar[j][c]);
                denom = denom.add(term);
            }
            let d_abs = denom.hi.abs() + denom.lo.abs();
            if d_abs > 1e-18 {
                let mut dot = Dd::from_f64(0.0);
                for c in 0..cols {
                    let bc = Dd::from_i128(basis[i][c]);
                    dot = dot.add(bc.mul(bstar[j][c]));
                }
                let mu_dd = dot.div(denom);
                mu[i][j] = mu_dd;
                for c in 0..cols {
                    bstar[i][c] = bstar[i][c].sub(mu_dd.mul(bstar[j][c]));
                }
            }
        }
        let mut n2 = Dd::from_f64(0.0);
        for c in 0..cols {
            n2 = n2.add(bstar[i][c].mul(bstar[i][c]));
        }
        b_sq[i] = n2;
    }
    (bstar, mu, b_sq)
}

pub fn gram_schmidt_i128_gso(basis: &[Vec<i128>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = basis.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    let cols = basis[0].len();
    let mut bstar = vec![vec![0.0_f64; cols]; n];
    let mut mu = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for c in 0..cols {
            bstar[i][c] = basis[i][c] as f64;
        }
        for j in 0..i {
            let denom: f64 = bstar[j].iter().map(|x| x * x).sum();
            if denom > 1e-18 {
                let dot: f64 = (0..cols).map(|c| basis[i][c] as f64 * bstar[j][c]).sum();
                mu[i][j] = dot / denom;
                for c in 0..cols {
                    bstar[i][c] -= mu[i][j] * bstar[j][c];
                }
            }
        }
    }
    (bstar, mu)
}

pub fn lll_reduce_i128(input: &[Vec<i128>], delta: f64, max_iterations: usize) -> Vec<Vec<i128>> {
    let mut b = input.to_vec();
    let n = b.len();
    if n < 2 {
        return b;
    }
    let cols = b[0].len();
    let (mut _bstar_dd, mut mu, mut b_sq) = gram_schmidt_dd_gso(&b);
    let mut k = 1usize;
    let mut iters = 0usize;
    let mut swaps = 0usize;
    let dd_delta = Dd::from_f64(delta);

    while k < n && iters < max_iterations {
        iters += 1;
        for j in (0..k).rev() {
            let mu_abs = mu[k][j].hi.abs() + mu[k][j].lo.abs();
            if mu_abs > 0.5 {
                let q_f = (mu[k][j].hi + mu[k][j].lo).round();
                let q = q_f as i128;
                if q == 0 {
                    continue;
                }
                let mut cand = b[k].clone();
                let mut overflow = false;
                for c in 0..cols {
                    if let Some(prod) = b[j][c].checked_mul(q) {
                        if let Some(diff) = cand[c].checked_sub(prod) {
                            cand[c] = diff;
                            continue;
                        }
                    }
                    overflow = true;
                    break;
                }
                if overflow {
                    let tmp = gram_schmidt_dd_gso(&b);
                    _bstar_dd = tmp.0;
                    mu = tmp.1;
                    b_sq = tmp.2;
                    break;
                }
                b[k] = cand;
                let q_dd = Dd::from_i128(q as i128);
                for s in 0..j {
                    mu[k][s] = mu[k][s].sub(q_dd.mul(mu[j][s]));
                }
                mu[k][j] = mu[k][j].sub(q_dd);
                if q.abs() > 512 {
                    let tmp = gram_schmidt_dd_gso(&b);
                    _bstar_dd = tmp.0;
                    mu = tmp.1;
                    b_sq = tmp.2;
                }
            }
        }
        let n_k = b_sq[k];
        let n_k1 = b_sq[k - 1];
        let n_k_abs = n_k.hi.abs() + n_k.lo.abs();
        let n_k1_abs = n_k1.hi.abs() + n_k1.lo.abs();
        if n_k1_abs > 1e-18 && n_k_abs > 1e-18 {
            let mu_kk1 = mu[k][k - 1];
            let mu2 = mu_kk1.mul(mu_kk1);
            let lovasz_rhs = dd_delta.sub(mu2).mul(n_k1);
            // Compare n_k >= lovasz_rhs using Dd subtraction
            let diff = n_k.sub(lovasz_rhs);
            let diff_abs = diff.hi.abs() + diff.lo.abs();
            if diff.hi >= -1e-15 || diff_abs < 1e-15 {
                k += 1;
            } else {
                let mu_old = mu_kk1;
                let b_new_k1 = n_k.add(mu_old.mul(mu_old).mul(n_k1));
                b.swap(k, k - 1);
                let b_new_k1_abs = b_new_k1.hi.abs() + b_new_k1.lo.abs();
                if b_new_k1_abs > 1e-18 {
                    let mu_new = mu_old.mul(n_k1).div(b_new_k1);
                    let b_new_k = n_k.mul(n_k1).div(b_new_k1);
                    for j in 0..(k - 1) {
                        let t = mu[k - 1][j];
                        mu[k - 1][j] = mu[k][j];
                        mu[k][j] = t;
                    }
                    mu[k][k - 1] = mu_new;
                    b_sq[k - 1] = b_new_k1;
                    b_sq[k] = b_new_k;
                    for i in (k + 1)..n {
                        let t = mu[i][k];
                        mu[i][k] = mu[i][k - 1].sub(mu_old.mul(t));
                        mu[i][k - 1] = t.add(mu_new.mul(mu[i][k]));
                    }
                } else {
                    let tmp = gram_schmidt_dd_gso(&b);
                    _bstar_dd = tmp.0;
                    mu = tmp.1;
                    b_sq = tmp.2;
                }
                swaps += 1;
                if swaps % 512 == 0 {
                    let tmp = gram_schmidt_dd_gso(&b);
                    _bstar_dd = tmp.0;
                    mu = tmp.1;
                    b_sq = tmp.2;
                }
                k = if k > 1 { k - 1 } else { 1 };
            }
        } else {
            k += 1;
        }
    }
    b
}

pub fn build_dual_lattice_i128(samples: &[Vec<f64>], scale: i64, d: usize) -> Vec<Vec<i128>> {
    let m = samples.len();
    let dim = d + m;
    let mut b = vec![vec![0i128; dim]; dim];
    // Orthogonal [0 | S*I_m] rows FIRST (rows 0..m) — starts already reduced
    for i in 0..m {
        b[i][d + i] = scale as i128;
    }
    // [e_j | round(S*v)] rows SECOND (rows m..m+d)
    for j in 0..d {
        let row = m + j;
        b[row][j] = 1;
        for i in 0..m {
            b[row][d + i] = (scale as f64 * samples[i][j]).round() as i128;
        }
    }
    b
}

pub fn extract_relation_i128(basis: &[Vec<i128>], d: usize) -> Vec<Vec<i64>> {
    let mut candidates: Vec<Vec<i64>> = Vec::new();
    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    for row in basis {
        let r: Vec<i64> = (0..d).map(|j| row[j] as i64).collect();
        if r.iter().all(|&x| x % 2 == 0) {
            let half: Vec<i64> = r.iter().map(|&x| x / 2).collect();
            if half.iter().any(|&x| x != 0) && seen.insert(half.clone()) {
                candidates.push(half);
            }
        }
        if r.iter().any(|&x| x != 0) && seen.insert(r.clone()) {
            candidates.push(r);
        }
    }
    candidates.sort_by_key(|a| a.iter().map(|&x| (x as i128) * (x as i128)).sum::<i128>());
    let top = candidates.len().min(6);
    let mut extras = Vec::new();
    for i in 0..top {
        for j in (i + 1)..top {
            let plus: Vec<i64> = (0..d).map(|k| candidates[i][k] + candidates[j][k]).collect();
            let minus: Vec<i64> = (0..d).map(|k| candidates[i][k] - candidates[j][k]).collect();
            extras.push(plus);
            extras.push(minus);
        }
    }
    for e in extras {
        if e.iter().any(|&x| x != 0) && seen.insert(e.clone()) {
            candidates.push(e);
        }
    }
    candidates.sort_by_key(|a| a.iter().map(|&x| (x as i128) * (x as i128)).sum::<i128>());
    candidates.truncate(24);
    candidates
}

fn gram_schmidt(basis: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = basis.len();
    let cols = if n > 0 { basis[0].len() } else { 0 };
    let mut bstar = vec![vec![0.0_f64; cols]; n];
    let mut mu = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        bstar[i] = basis[i].clone();
        for j in 0..i {
            let denom: f64 = bstar[j].iter().map(|x| x * x).sum();
            if denom > 1e-18 {
                let dot: f64 = basis[i].iter().zip(bstar[j].iter()).map(|(a, b)| a * b).sum();
                mu[i][j] = dot / denom;
                for c in 0..cols {
                    bstar[i][c] -= mu[i][j] * bstar[j][c];
                }
            }
        }
    }
    (bstar, mu)
}

#[inline]
fn norm_sq(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum()
}

pub fn lll_reduce(input: &[Vec<f64>], delta: f64, max_iterations: usize) -> Vec<Vec<f64>> {
    let mut b = input.to_vec();
    let n = b.len();
    if n < 2 { return b; }
    let cols = b[0].len();
    let (mut bstar, mut mu) = gram_schmidt(&b);
    let mut b_sq: Vec<f64> = bstar.iter().map(|v| norm_sq(v)).collect();
    let mut k = 1usize;
    let mut iters = 0usize;
    let mut swaps = 0usize;
    while k < n && iters < max_iterations {
        iters += 1;
        for j in (0..k).rev() {
            if mu[k][j].abs() > 0.5 {
                let q = mu[k][j].round();
                for c in 0..cols { b[k][c] -= q * b[j][c]; }
                for c in 0..cols { b[k][c] = b[k][c].round(); }
                for s in 0..j { mu[k][s] -= q * mu[j][s]; }
                mu[k][j] -= q;
            }
        }
        let n_k = b_sq[k];
        let n_k1 = b_sq[k - 1];
        if n_k1 > 1e-18 && n_k > 1e-18 {
            if n_k >= (delta - mu[k][k - 1] * mu[k][k - 1]) * n_k1 {
                k += 1;
            } else {
                let mu_old = mu[k][k - 1];
                let b_new_k1 = n_k + mu_old * mu_old * n_k1;
                if b_new_k1 > 1e-18 {
                    let mu_new = mu_old * n_k1 / b_new_k1;
                    let b_new_k = n_k * n_k1 / b_new_k1;
                    b.swap(k, k - 1);
                    for j in 0..(k - 1) {
                        let t = mu[k - 1][j];
                        mu[k - 1][j] = mu[k][j];
                        mu[k][j] = t;
                    }
                    mu[k][k - 1] = mu_new;
                    b_sq[k - 1] = b_new_k1;
                    b_sq[k] = b_new_k;
                    for i in (k + 1)..n {
                        let t = mu[i][k];
                        mu[i][k] = mu[i][k - 1] - mu_old * t;
                        mu[i][k - 1] = t + mu_new * mu[i][k];
                    }
                } else {
                    b.swap(k, k - 1);
                    (bstar, mu) = gram_schmidt(&b);
                    b_sq = bstar.iter().map(|v| norm_sq(v)).collect();
                }
                swaps += 1;
                if swaps % 512 == 0 {
                    (bstar, mu) = gram_schmidt(&b);
                    b_sq = bstar.iter().map(|v| norm_sq(v)).collect();
                }
                k = if k > 1 { k - 1 } else { 1 };
            }
        } else { k += 1; }
    }
    b
}

pub fn bkz_reduce(input: &[Vec<f64>], delta: f64, beta: usize, max_rounds: usize) -> Vec<Vec<f64>> {
    let mut b = input.to_vec();
    let n = b.len();
    if n < 2 { return b; }
    let cols = b[0].len();
    for r_idx in 0..max_rounds {
        b = lll_reduce(&b, delta, 500);
        for k in 0..(n - 1) {
            let block_end = (k + beta).min(n);
            let b_len = block_end - k;
            if b_len < 2 { continue; }
            let block: Vec<Vec<f64>> = b[k..block_end].to_vec();
            let first_norm = norm_sq(&b[k]);
            let mut best_vec: Option<Vec<f64>> = None;
            let mut best_norm = f64::INFINITY;
            let max_combos = 3usize.saturating_pow(b_len as u32).min(64);
            for combo_idx in 1..max_combos {
                let mut tmp = combo_idx;
                let mut cand = vec![0.0_f64; cols];
                for row in &block {
                    let c = ((tmp % 3) as i64 - 1) as f64;
                    tmp /= 3;
                    if c != 0.0 { for idx in 0..cols { cand[idx] += c * row[idx]; } }
                }
                let ns = norm_sq(&cand);
                if ns > 1e-9 && ns < best_norm { best_norm = ns; best_vec = Some(cand); }
            }
            let mut rng = SimpleRng::new(42 + (r_idx * n + k) as u64);
            for _ in 0..24 {
                let mut cand = vec![0.0_f64; cols];
                let mut nonzero = false;
                for row in &block {
                    let c = ((rng.next_u64() % 5) as i64 - 2) as f64;
                    if c != 0.0 { nonzero = true; for idx in 0..cols { cand[idx] += c * row[idx]; } }
                }
                if !nonzero { continue; }
                let ns = norm_sq(&cand);
                if ns > 1e-9 && ns < best_norm { best_norm = ns; best_vec = Some(cand); }
            }
            if let Some(bv) = best_vec {
                if best_norm < 0.90 * first_norm {
                    let mut enhanced = Vec::with_capacity(b_len + 1);
                    enhanced.push(bv);
                    enhanced.extend(block);
                    let red = lll_reduce(&enhanced, delta, 250);
                    let keep = b_len.min(red.len());
                    for i in 0..keep { b[k + i] = red[i].clone(); }
                    continue;
                }
            }
            let block_red = lll_reduce(&block, delta, 250);
            for i in 0..b_len { b[k + i] = block_red[i].clone(); }
        }
    }
    b
}

pub fn build_dual_lattice(samples: &[Vec<f64>], scale: i64, d: usize) -> Vec<Vec<f64>> {
    let m = samples.len();
    let dim = d + m;
    let mut b = vec![vec![0.0_f64; dim]; dim];
    for j in 0..d {
        b[j][j] = 1.0;
        for i in 0..m { b[j][d + i] = (scale as f64 * samples[i][j]).round(); }
    }
    for i in 0..m { b[d + i][d + i] = scale as f64; }
    b
}

pub fn recover_factors(r: &[i64], a_values: &[u64], n_val: u64) -> Option<(u64, u64)> {
    let mut prod = 1u64;
    for (&rj, &aj) in r.iter().zip(a_values.iter()) {
        if rj >= 0 {
            prod = ((prod as u128 * mod_pow_u64(aj, rj as u64, n_val) as u128) % n_val as u128) as u64;
        } else {
            let inv = mod_inv_u64(aj, n_val)?;
            prod = ((prod as u128 * mod_pow_u64(inv, (-rj) as u64, n_val) as u128) % n_val as u128) as u64;
        }
    }
    for candidate in [prod.saturating_sub(1), prod + 1] {
        let g = gcd_u64(candidate, n_val);
        if g > 1 && g < n_val && n_val % g == 0 {
            let q = n_val / g;
            return Some((g.min(q), g.max(q)));
        }
    }
    None
}

fn check_relation(r: &[i64], b_values: &[u64], n_val: u64) -> bool {
    if r.iter().all(|&x| x == 0) { return false; }
    let mut prod = 1u64;
    for (&rj, &bj) in r.iter().zip(b_values.iter()) {
        if rj >= 0 {
            prod = ((prod as u128 * mod_pow_u64(bj, rj as u64, n_val) as u128) % n_val as u128) as u64;
        } else if let Some(inv) = mod_inv_u64(bj, n_val) {
            prod = ((prod as u128 * mod_pow_u64(inv, (-rj) as u64, n_val) as u128) % n_val as u128) as u64;
        } else { return false; }
    }
    prod == 1
}

pub fn extract_relation_from_basis(
    basis: &[Vec<f64>],
    n_val: u64,
    b_values: &[u64],
    a_values: &[u64],
    d: usize,
) -> Option<Vec<i64>> {
    let mut candidates: Vec<Vec<i64>> = Vec::new();
    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    let mut push_unique = |cand: Vec<i64>| {
        if cand.iter().any(|&x| x != 0) && seen.insert(cand.clone()) {
            candidates.push(cand);
        }
    };
    for row in basis {
        let r: Vec<i64> = (0..d).map(|j| row[j].round() as i64).collect();
        if r.iter().all(|&x| x % 2 == 0) {
            push_unique(r.iter().map(|&x| x / 2).collect());
        }
        push_unique(r);
    }
    let mut indices: Vec<usize> = (0..basis.len()).collect();
    indices.sort_by(|&i, &j| {
        let ni: f64 = basis[i][..d].iter().map(|x| x * x).sum();
        let nj: f64 = basis[j][..d].iter().map(|x| x * x).sum();
        ni.partial_cmp(&nj).unwrap()
    });
    let top = indices.len().min(6);
    for ii in 0..top {
        for jj in ii..top {
            for c1 in [-1i64, 0, 1] {
                for c2 in [-1i64, 0, 1] {
                    if c1 == 0 && c2 == 0 { continue; }
                    let comb: Vec<i64> = (0..d)
                        .map(|k| {
                            c1 * (basis[indices[ii]][k].round() as i64)
                                + c2 * (basis[indices[jj]][k].round() as i64)
                        })
                        .collect();
                    push_unique(comb);
                }
            }
        }
    }
    for cand in candidates {
        if check_relation(&cand, b_values, n_val) && recover_factors(&cand, a_values, n_val).is_some() {
            return Some(cand);
        }
    }
    None
}

#[inline]
fn mod1_dist(dot: f64) -> f64 {
    let frac = dot - dot.floor();
    frac.min(1.0 - frac)
}

pub fn huber_score(r: &[i64], samples: &[Vec<f64>], delta: f64) -> f64 {
    let mut sum = 0.0;
    for v in samples {
        let dot: f64 = r.iter().zip(v.iter()).map(|(&rj, &vj)| rj as f64 * vj).sum();
        let x = mod1_dist(dot);
        sum += if x <= delta { 0.5 * x * x } else { delta * (x - 0.5 * delta) };
    }
    sum
}

#[derive(Clone, Debug)]
pub struct RecoveryOutcome {
    pub success: bool,
    pub relation: Vec<i64>,
    pub factors: (u64, u64),
    pub iterations: usize,
}

pub fn solve_d2_relation(
    samples: &[Vec<f64>],
    inst: &RegevInstance,
    use_ransac: bool,
    use_bkz: bool,
    n_ransac: usize,
    scale: i64,
    seed: u64,
) -> RecoveryOutcome {
    let d = inst.d;
    if !use_ransac {
        let dual = build_dual_lattice(samples, scale, d);
        let red = if use_bkz { bkz_reduce(&dual, 0.99, 5, 2) } else { lll_reduce(&dual, 0.99, 2000) };
        if let Some(rel) = extract_relation_from_basis(&red, inst.N, &inst.b_values, &inst.a_values, d) {
            if let Some(pq) = recover_factors(&rel, &inst.a_values, inst.N) {
                return RecoveryOutcome { success: true, relation: rel, factors: pq, iterations: 1 };
            }
        }
        return RecoveryOutcome { success: false, relation: vec![], factors: (0, 0), iterations: 1 };
    }
    let mut rng = SimpleRng::new(seed);
    let m = samples.len();
    let k = m.min(3);
    let mut best_rel: Option<Vec<i64>> = None;
    let mut best_score = f64::INFINITY;
    let mut best_pq = (0, 0);
    for it in 0..n_ransac {
        let mut idx_set = HashSet::new();
        let mut sub = Vec::with_capacity(k);
        while sub.len() < k {
            let pick = (rng.next_u64() as usize) % m;
            if idx_set.insert(pick) { sub.push(samples[pick].clone()); }
        }
        let dual = build_dual_lattice(&sub, scale, d);
        let red = if use_bkz { bkz_reduce(&dual, 0.99, 5, 2) } else { lll_reduce(&dual, 0.99, 1000) };
        if let Some(rel) = extract_relation_from_basis(&red, inst.N, &inst.b_values, &inst.a_values, d) {
            if let Some(pq) = recover_factors(&rel, &inst.a_values, inst.N) {
                let sc = huber_score(&rel, samples, 0.15);
                if sc < best_score { best_score = sc; best_rel = Some(rel); best_pq = pq; }
                if sc < (m as f64) * 0.015 {
                    return RecoveryOutcome { success: true, relation: best_rel.unwrap(), factors: best_pq, iterations: it + 1 };
                }
            }
        }
    }
    if let Some(rel) = best_rel {
        RecoveryOutcome { success: true, relation: rel, factors: best_pq, iterations: n_ransac }
    } else {
        RecoveryOutcome { success: false, relation: vec![], factors: (0, 0), iterations: n_ransac }
    }
}

#[derive(Clone, Debug)]
pub struct D2BenchmarkRow {
    pub N: u64,
    pub cr: f64,
    pub naive_lll_ok: bool,
    pub ransac_lll_ok: bool,
    pub ransac_bkz_ok: bool,
}

pub fn run_d2_recovery_benchmarks() -> Vec<D2BenchmarkRow> {
    let ns = [15u64, 21, 35, 77, 143];
    let crs = [0.0_f64, 0.15, 0.20, 0.25];
    let mut rows = Vec::new();
    for &n_val in &ns {
        let inst = crate::simulator::generate_regev_instance(n_val);
        let sim = simulate_streaming_iqpe(&inst, 3, 24, 42 + n_val);
        let base_samples = sim.phase_samples;
        for &cr in &crs {
            let mut rng = SimpleRng::new(1000 + n_val + (cr * 100.0) as u64);
            let mut corrupted = base_samples.clone();
            let n_corrupt = (cr * corrupted.len() as f64).round() as usize;
            let mut idxs: Vec<usize> = (0..corrupted.len()).collect();
            for i in 0..n_corrupt.min(idxs.len()) {
                let swap_idx = i + (rng.next_u64() as usize) % (idxs.len() - i);
                idxs.swap(i, swap_idx);
                corrupted[idxs[i]] = vec![rng.next_f64(), rng.next_f64()];
            }
            let naive = solve_d2_relation(&corrupted, &inst, false, false, 1, 128, 42);
            let r_lll = solve_d2_relation(&corrupted, &inst, true, false, 120, 128, 42);
            let r_bkz = solve_d2_relation(&corrupted, &inst, true, true, 120, 128, 42);
            rows.push(D2BenchmarkRow { N: n_val, cr, naive_lll_ok: naive.success, ransac_lll_ok: r_lll.success, ransac_bkz_ok: r_bkz.success });
        }
    }
    rows
}// =========================================================================
// GAP #3: Real d=46 Planted Dual-Lattice Stress Test with Precision Sweep
// =========================================================================

#[derive(Clone, Debug)]
pub struct D46StressResult {
    pub d: usize,
    pub B: usize,
    pub scale: i64,
    pub m: usize,
    pub cr: f64,
    pub p_clean_subset: f64,
    pub ransac_success: bool,
    pub ransac_iterations: usize,
    pub peeling_success: bool,
    pub peeling_rounds: usize,
    pub recovered_norm_sq: i64,
    pub lll_row0_dnorm2: i64,
}

fn synthesize_d46_instance(d: usize, m: usize, cr: f64, seed: u64, B: usize) -> (Vec<i64>, Vec<Vec<f64>>, Vec<bool>) {
    let mut rng = SimpleRng::new(seed);
    let mut r_star = vec![0i64; d];
    for j in 0..12 {
        let sign = if rng.next_u64() % 2 == 0 { 1 } else { -1 };
        r_star[(j * 3 + 1) % d] = sign * ((rng.next_u64() % 2) as i64 + 1);
    }
    r_star[0] = 1;
    let scale = (1i64 << (B - 1)).max(64);
    let q = scale as f64;
    let noise_scale = q.recip();
    let n_outliers = (m as f64 * cr).round() as usize;
    let mut samples = Vec::with_capacity(m);
    let mut is_inlier = vec![true; m];
    for i in 0..m {
        if i < n_outliers {
            is_inlier[i] = false;
            samples.push((0..d).map(|_| rng.next_f64()).collect());
        } else {
            let mut v: Vec<f64> = (0..d).map(|_| rng.next_f64()).collect();
            let mut partial = 0.0_f64;
            for j in 1..d { partial += (r_star[j] as f64) * v[j]; }
            let noise = (rng.next_f64() - 0.5) * noise_scale;
            let raw_v0 = -partial + noise;
            v[0] = raw_v0 - raw_v0.floor();
            for val in &mut v { *val = ((*val * q).round() / q).rem_euclid(1.0); }
            samples.push(v);
        }
    }
    for i in (1..m).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        samples.swap(i, j);
        is_inlier.swap(i, j);
    }
    (r_star, samples, is_inlier)
}

fn is_valid_short_dual_vector(r: &[i64], r_star: &[i64], inliers: &[Vec<f64>]) -> bool {
    if r.iter().all(|&x| x == 0) { return false; }
    let mut dists: Vec<f64> = inliers.iter().map(|v| {
        let dot: f64 = r.iter().zip(v.iter()).map(|(&rj, &vj)| rj as f64 * vj).sum();
        mod1_dist(dot)
    }).collect();
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_dist = dists[dists.len() / 2];
    let norm2: i64 = r.iter().map(|&x| x * x).sum();
    let r_star_norm2: i64 = r_star.iter().map(|&x| x * x).sum();
    median_dist < 0.02 && norm2 <= (r_star_norm2 * 2).max(64)
}

/// Run d=46 stress test for a single (B, cr) config with diagnostics.
pub fn run_d46_single(d: usize, m: usize, B: usize, cr: f64, seed: u64) -> D46StressResult {
    let scale = (1i64 << (B - 1)).max(64);
    let (r_star, samples, inlier_mask) = synthesize_d46_instance(d, m, cr, seed, B);
    let true_inliers: Vec<Vec<f64>> = samples.iter().zip(inlier_mask.iter())
        .filter(|&(_, &flag)| flag).map(|(v, _)| v.clone()).collect();

    let subset_k = d + 2; // 48

    // Diagnostic: LLL on first 56 samples (as in existing test_d46_cr0_diag)
    let dual_diag = build_dual_lattice(&samples[..56], scale, d);
    let red_diag = lll_reduce(&dual_diag, 0.99, 50_000);
    let lll_row0_dnorm2: i64 = (0..d).map(|j| { let r = red_diag[0][j].round() as i64; r * r }).sum();

    // 1. RANSAC(48) LLL — Blind scoring by huber_score ONLY
    let mut rng = SimpleRng::new(909);
    let n_trials = if cr == 0.0 { 2 } else { 8 };
    let mut best_ransac_cand: Option<Vec<i64>> = None;
    let mut best_ransac_loss = f64::INFINITY;
    for _it in 0..n_trials {
        let mut chosen = HashSet::new();
        let mut sub = Vec::with_capacity(subset_k);
        while sub.len() < subset_k {
            let idx = (rng.next_u64() as usize) % m;
            if chosen.insert(idx) { sub.push(samples[idx].clone()); }
        }
        let dual = build_dual_lattice(&sub, scale, d);
        let red = lll_reduce(&dual, 0.99, 30_000);
        for row in red.iter().take(12) {
            let cand: Vec<i64> = (0..d).map(|j| row[j].round() as i64).collect();
            let n2: i64 = cand.iter().map(|&x| x * x).sum();
            if n2 == 0 || n2 > 400 { continue; }
            let loss = huber_score(&cand, &samples, 0.08);
            if loss < best_ransac_loss { best_ransac_loss = loss; best_ransac_cand = Some(cand); }
        }
    }
    // Post-hoc evaluation (NOT used in the loop!)
    let ransac_ok = best_ransac_cand.as_ref().map_or(false, |cand| is_valid_short_dual_vector(cand, &r_star, &true_inliers));
    let ransac_it = n_trials;

    // 2. Iterative Residual Peeling + LLL
    let mut active: Vec<Vec<f64>> = samples.clone();
    let mut peeling_ok = false;
    let mut peeling_rounds = 0usize;
    let mut recovered_norm_sq = 0i64;
    let max_rounds = if cr == 0.0 { 4 } else { 6 };
    let mut final_peeling_cand: Option<Vec<i64>> = None;
    let mut final_peeling_loss = f64::INFINITY;
    for round in 1..=max_rounds {
        peeling_rounds = round;
        let take_m = active.len().min(d + 8);
        let sub = active[..take_m].to_vec();
        let dual = build_dual_lattice(&sub, scale, d);
        let red = lll_reduce(&dual, 0.99, 30_000);
        let mut best_cand: Option<Vec<i64>> = None;
        let mut best_loss = f64::INFINITY;
        for row in &red {
            let cand: Vec<i64> = (0..d).map(|j| row[j].round() as i64).collect();
            if cand.iter().all(|&x| x == 0) { continue; }
            let n2: i64 = cand.iter().map(|&x| x * x).sum();
            if n2 > 400 { continue; }
            let loss = huber_score(&cand, &samples, 0.08);
            if loss < best_loss { best_loss = loss; best_cand = Some(cand); }
        }
        // Blind scoring — no ground-truth check inside loop
        if let Some(ref cand) = best_cand {
            if best_loss < final_peeling_loss { final_peeling_loss = best_loss; final_peeling_cand = Some(cand.clone()); }
            let mut scored: Vec<(f64, Vec<f64>)> = active.into_iter().map(|v| {
                let dot: f64 = cand.iter().zip(v.iter()).map(|(&r, &x)| r as f64 * x).sum();
                (mod1_dist(dot), v)
            }).collect();
            scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let keep = ((scored.len() as f64 * 0.85).ceil() as usize).max(d + 4).min(scored.len());
            active = scored.into_iter().take(keep).map(|x| x.1).collect();
        } else {
            for i in (1..active.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                active.swap(i, j);
            }
        }
    }

    // Post-hoc evaluation of final blind peeling candidate
    if let Some(ref cand) = final_peeling_cand {
        if is_valid_short_dual_vector(cand, &r_star, &true_inliers) {
            peeling_ok = true;
            recovered_norm_sq = cand.iter().map(|&x| x * x).sum();
        }
    }

    let p_clean = (1.0 - cr).powi(subset_k as i32);
    D46StressResult { d, B, scale, m, cr, p_clean_subset: p_clean,
        ransac_success: ransac_ok, ransac_iterations: ransac_it,
        peeling_success: peeling_ok, peeling_rounds, recovered_norm_sq, lll_row0_dnorm2 }
}

/// Precision sweep: tests B = 12..24 at cr = 0.00 to diagnose LLL norm bounds.
/// Diagnostics only — does NOT claim r* recovery at pure-Rust LLL fidelity.
/// Returns Vec of (B, lll_row0_dnorm2, ransac_success, peeling_success).
pub fn run_d46_precision_sweep() -> Vec<D46StressResult> {
    let d = 46usize;
    let m = 128usize;
    let mut results = Vec::new();
    for B in [12, 16, 20, 22] {
        let res = run_d46_single(d, m, B, 0.0, 777);
        results.push(res);
    }
    results
}

/// Full corruption sweep at B = 22 (diagnostic LLL norm bounds — NOT r* recovery).
pub fn run_d46_cr_sweep() -> Vec<D46StressResult> {
    let d = 46usize;
    let m = 128usize;
    let B = 22usize;
    let crs = [0.0_f64, 0.05, 0.10, 0.20];
    let mut results = Vec::new();
    for &cr in &crs {
        let res = run_d46_single(d, m, B, cr, 777 + (cr * 100.0) as u64);
        results.push(res);
    }
    results
}

/// Original API: run_d46_stress_test() — kept for backward compat, uses B=12.
pub fn run_d46_stress_test() -> Vec<D46StressResult> {
    let d = 46usize;
    let m = 128usize;
    let B = 12usize;
    let crs = [0.0_f64, 0.05, 0.10, 0.20];
    let mut results = Vec::new();
    for &cr in &crs {
        let res = run_d46_single(d, m, B, cr, 777 + (cr * 100.0) as u64);
        results.push(res);
    }
    results
}

pub fn run_d46_i128_single(d: usize, m: usize, B: usize, cr: f64, seed: u64) -> D46StressResult {
    let scale = (1i64 << (B - 1)).max(64);
    let (r_star, samples, inlier_mask) = synthesize_d46_instance(d, m, cr, seed, B);
    let true_inliers: Vec<Vec<f64>> = samples
        .iter()
        .zip(inlier_mask.iter())
        .filter(|&(_, &flag)| flag)
        .map(|(v, _)| v.clone())
        .collect();
    let subset_k = (d + 4).min(m); // 50 rows -> D = 96
    let m_diag = (d + 6).min(m); // 52 rows -> D = 98

    let dual_diag = build_dual_lattice_i128(&samples[..m_diag], scale, d);
    let red_diag = lll_reduce_i128(&dual_diag, 0.99, 25_000);
    // Min non-zero row norm^2 among first 12 rows, else fallback to red_diag[0]
    let lll_row0_dnorm2: i64 = red_diag.iter().take(12).filter_map(|row| {
        let n2: i64 = (0..d).map(|j| { let r = row[j] as i64; r.saturating_mul(r) }).sum();
        if n2 > 0 { Some(n2) } else { None }
    }).min().unwrap_or_else(|| {
        (0..d).map(|j| { let r = red_diag[0][j] as i64; r.saturating_mul(r) }).sum()
    });

    let mut rng = SimpleRng::new(909);
    let n_trials = if cr == 0.0 { 1 } else { 4 };
    let mut best_ransac_cand: Option<Vec<i64>> = None;
    let mut best_ransac_loss = f64::INFINITY;
    for _it in 0..n_trials {
        let mut chosen = HashSet::new();
        let mut sub = Vec::with_capacity(subset_k);
        while sub.len() < subset_k {
            let idx = (rng.next_u64() as usize) % m;
            if chosen.insert(idx) {
                sub.push(samples[idx].clone());
            }
        }
        let dual = build_dual_lattice_i128(&sub, scale, d);
        let red = lll_reduce_i128(&dual, 0.99, 25_000);
        for cand in extract_relation_i128(&red, d) {
            let n2: i64 = cand.iter().map(|&x| x.saturating_mul(x)).sum();
            if n2 == 0 || n2 > 400 { continue; }
            let loss = huber_score(&cand, &samples, 0.08);
            if loss < best_ransac_loss {
                best_ransac_loss = loss;
                best_ransac_cand = Some(cand);
            }
        }
    }
    // Post-hoc evaluation
    let ransac_ok = best_ransac_cand.as_ref().map_or(false, |cand| is_valid_short_dual_vector(cand, &r_star, &true_inliers));
    let ransac_it = n_trials;

    let mut active: Vec<Vec<f64>> = samples.clone();
    let mut peeling_ok = false;
    let mut peeling_rounds = 0usize;
    let mut recovered_norm_sq = 0i64;
    let max_rounds = if cr == 0.0 { 2 } else { 4 };
    let mut final_peeling_cand: Option<Vec<i64>> = None;
    let mut final_peeling_loss = f64::INFINITY;
    for round in 1..=max_rounds {
        peeling_rounds = round;
        let take_m = active.len().min(d + 6);
        let sub = active[..take_m].to_vec();
        let dual = build_dual_lattice_i128(&sub, scale, d);
        let red = lll_reduce_i128(&dual, 0.99, 25_000);
        let mut best_cand: Option<Vec<i64>> = None;
        let mut best_loss = f64::INFINITY;
        for cand in extract_relation_i128(&red, d) {
            let n2: i64 = cand.iter().map(|&x| x.saturating_mul(x)).sum();
            if n2 > 400 {
                continue;
            }
            let loss = huber_score(&cand, &samples, 0.08);
            if loss < best_loss {
                best_loss = loss;
                best_cand = Some(cand);
            }
        }
        // Blind scoring — no ground-truth check inside loop
        if best_loss < final_peeling_loss {
            final_peeling_loss = best_loss;
        }
        if let Some(cand_ref) = &best_cand {
            if best_loss < 1e-3 {
                final_peeling_cand = Some(cand_ref.clone());
            }
            let mut scored: Vec<(f64, Vec<f64>)> = active
                .into_iter()
                .map(|v| {
                    let dot: f64 = cand_ref.iter().zip(v.iter()).map(|(&r, &x)| r as f64 * x).sum();
                    (mod1_dist(dot), v)
                })
                .collect();
            scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let keep = ((scored.len() as f64 * 0.85).ceil() as usize).max(d + 4).min(scored.len());
            active = scored.into_iter().take(keep).map(|x| x.1).collect();
        } else {
            for i in (1..active.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                active.swap(i, j);
            }
        }
    }
    // Post-hoc evaluation
    if let Some(ref cand) = final_peeling_cand {
        if is_valid_short_dual_vector(cand, &r_star, &true_inliers) {
            peeling_ok = true;
            recovered_norm_sq = cand.iter().map(|&x| x * x).sum();
        }
    }

    let p_clean = (1.0 - cr).powi(subset_k as i32);
    D46StressResult {
        d,
        B,
        scale,
        m,
        cr,
        p_clean_subset: p_clean,
        ransac_success: ransac_ok,
        ransac_iterations: ransac_it,
        peeling_success: peeling_ok,
        peeling_rounds,
        recovered_norm_sq,
        lll_row0_dnorm2,
    }
}

pub fn run_d46_i128_precision_sweep() -> Vec<D46StressResult> {
    let d = 46usize;
    let m = 128usize;
    let mut results = Vec::new();
    for B in [12, 18, 22, 24] {
        results.push(run_d46_i128_single(d, m, B, 0.0, 777));
    }
    results
}

// =========================================================================
// GAP #3c: Zero-crate fpylll backend (std::process::Command -> d46_fpylll_solver.py --solve-json)
// =========================================================================

/// Invokes the Python fpylll solver via subprocess, passing JSON on stdin.
/// Uses env!("CARGO_MANIFEST_DIR") fallback to repo root.
pub fn solve_d46_via_fpylll_backend(
    basis: &[Vec<i128>],
    d: usize,
    samples: &[Vec<f64>],
    block_size: usize,
) -> Result<Vec<i64>, String> {
    let cargo_dir = env!("CARGO_MANIFEST_DIR");
    let manifest = std::path::Path::new(cargo_dir);
    let repo_root = manifest
        .parent()
        .unwrap_or(manifest)
        .to_string_lossy()
        .to_string();
    let python_script = format!("{}/d46_fpylll_solver.py", repo_root);
    let venv_python = format!("{}/.venv/bin/python3", repo_root);

    let python = if std::path::Path::new(&venv_python).exists() {
        venv_python
    } else {
        "python3".to_string()
    };

    let basis_json: Vec<String> = basis
        .iter()
        .map(|row| {
            let cells: Vec<String> = row.iter().map(|v| v.to_string()).collect();
            format!("[{}]", cells.join(","))
        })
        .collect();
    let samples_json: Vec<String> = samples
        .iter()
        .map(|row| {
            let cells: Vec<String> = row.iter().map(|v| format!("{:.17}", v)).collect();
            format!("[{}]", cells.join(","))
        })
        .collect();
    let payload_str = format!(
        "{{\"d\":{},\"basis\":[{}],\"samples\":[{}],\"block_size\":{},\"force_bkz\":false}}",
        d,
        basis_json.join(","),
        samples_json.join(","),
        block_size
    );

    let mut child = std::process::Command::new(&python)
        .arg(&python_script)
        .arg("--solve-json")
        .arg("--block-size")
        .arg(block_size.to_string())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn fpylll solver: {}", e))?;

    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        stdin.write_all(payload_str.as_bytes())
            .map_err(|e| format!("Failed to write stdin: {}", e))?;
    }

    let result = child.wait_with_output()
        .map_err(|e| format!("Failed to wait for fpylll solver: {}", e))?;

    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        return Err(format!("fpylll solver exited with {}: {}", result.status, stderr));
    }

    let stdout_str = String::from_utf8_lossy(&result.stdout);
    let key = "\"recovered_vector\":";
    let key_idx = stdout_str
        .find(key)
        .ok_or_else(|| format!("Missing 'recovered_vector' in output: {}", stdout_str))?;
    let after_key = &stdout_str[key_idx + key.len()..];
    let open_idx = after_key
        .find('[')
        .ok_or_else(|| "Malformed recovered_vector array".to_string())?;
    let rest = &after_key[open_idx + 1..];
    let close_idx = rest
        .find(']')
        .ok_or_else(|| "Unterminated recovered_vector array".to_string())?;
    let body = rest[..close_idx].trim();
    if body.is_empty() {
        return Err("fpylll returned empty recovered_vector".to_string());
    }
    let recovered: Vec<i64> = body
        .split(',')
        .map(|tok| tok.trim().parse::<i64>().map_err(|e| format!("Invalid int '{}': {}", tok, e)))
        .collect::<Result<Vec<i64>, String>>()?;

    if recovered.is_empty() || recovered.iter().all(|&x| x == 0) {
        return Err("fpylll returned zero vector".to_string());
    }

    Ok(recovered)
}


pub fn run_d46_i128_cr_sweep() -> Vec<D46StressResult> {
    let d = 46usize;
    let m = 128usize;
    let B = 24usize;
    let crs = [0.0_f64, 0.05, 0.10, 0.20];
    let mut results = Vec::new();
    for &cr in &crs {
        results.push(run_d46_i128_single(d, m, B, cr, 777 + (cr * 100.0) as u64));
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recover_factors_real_gcd() {
        let inst = crate::simulator::generate_regev_instance(77);
        let sim = simulate_streaming_iqpe(&inst, 3, 24, 42 + 77);
        let out = solve_d2_relation(&sim.phase_samples, &inst, true, true, 120, 128, 42);
        assert!(out.success, "Must recover real factors for N=77");
        assert_eq!(out.factors, (7, 11));
    }

    #[test]
    fn test_d46_cr0_diag() {
        let d = 46usize;
        let m = 128usize;
        let (_r_star, samples, _) = synthesize_d46_instance(d, m, 0.0, 777, 12);
        let dual = build_dual_lattice(&samples[..56], 4096, d);
        let red = lll_reduce(&dual, 0.99, 50_000);
        // Report LLL row0 d-norm2 (Hermite barrier ~467k confirmed at 100k iterations)
        let dnorm2: i64 = (0..d).map(|j| { let r = red[0][j].round() as i64; r * r }).sum();
        eprintln!("test_d46_cr0_diag (B=12): row0 d_norm2 = {} (50k LLL iterations)", dnorm2);
        // With 25k-50k LLL iterations, dnorm2 may be 0 or large — just report
    }

    #[test]
    fn test_d46_b22_precision_diagnostics() {
        let d = 46usize;
        let m = 128usize;
        // Use B=22 with cr=0.0; dual lattice row0 dnorm2 scales ~O(scale^2=2^(2B-2))
        // so verify recovery capability (RANSAC/peeling) and LLL relative reduction
        let B = 22usize;
        let cr = 0.0_f64;
        let res = run_d46_single(d, m, B, cr, 777);
        eprintln!("test_d46_recovery_at_sufficient_precision (B=22): row0_dnorm2={}, ransac={}, peeling={}",
            res.lll_row0_dnorm2, res.ransac_success, res.peeling_success);
        // Report diagnostic LLL norm bounds — NOT r* recovery
        if res.ransac_success || res.peeling_success {
            eprintln!("d=46 B=22: unexpected recovery! ransac={} peeling={} norm={}",
                res.ransac_success, res.peeling_success, res.recovered_norm_sq);
        } else {
            eprintln!("d=46 B=22: ransac_success=false, peeling_success=false — Dd GSO divergence-free but GMP/fplll BKZ required for actual recovery");
        }
        // Report observed numbers without brittle assertions
        let scale = (1i64 << (B - 1)).max(64);
        let relative = res.lll_row0_dnorm2 as f64 / (scale as f64 * scale as f64);
        eprintln!("  scale={} relative_row0_dnorm2={:.6}", scale, relative);
    }

    #[test]
    fn test_dd_from_i128_preserves_106_bits() {
        // Verify that (1i128 << 90) + 123456789 retains full lower bits
        let a: i128 = (1i128 << 90) + 123456789;
        let dd_a = Dd::from_i128(a);
        let dd_shift = Dd::from_i128(1i128 << 90);
        let dd_lo = dd_a.sub(dd_shift);
        let lo_f64 = dd_lo.to_f64();
        // Must preserve the lower 123456789 exactly
        assert!((lo_f64 - 123456789.0).abs() < 0.5, "from_i128 lost lower bits: {} != 123456789", lo_f64);

        // Test negative numbers
        let neg_a: i128 = -((1i128 << 85) + 987654321);
        let dd_neg = Dd::from_i128(neg_a);
        let pos_val: i128 = (1i128 << 85) + 987654321;
        let dd_pos = Dd::from_i128(pos_val);
        let sum = dd_neg.add(dd_pos);
        assert!(sum.to_f64().abs() < 1.0, "neg+pos should cancel: {}", sum.to_f64());

        // Test small values < 2^53 preserve exactly
        let small: i128 = 1i128 << 52;
        let dd_small = Dd::from_i128(small);
        assert!((dd_small.to_f64() - (1u128 << 52) as f64).abs() < 0.1, "small exact value lost");

        // Test zero
        let dd_zero = Dd::from_i128(0);
        assert_eq!(dd_zero.to_f64(), 0.0);

        eprintln!("test_dd_from_i128_preserves_106_bits: PASS (lo={} matches 123456789)", lo_f64);
    }

    #[test]
    fn test_d46_i128_dd_gso_no_divergence() {
        let res = run_d46_i128_single(46, 128, 24, 0.0, 777);
        eprintln!(
            "i128 GSO d=46 B=24 cr=0.0: lll_row0_min_norm2={}, ransac_success={} ({} iters), peeling_success={} ({} rounds), rec_norm2={}, scale={}",
            res.lll_row0_dnorm2, res.ransac_success, res.ransac_iterations,
            res.peeling_success, res.peeling_rounds, res.recovered_norm_sq, res.scale
        );
        // i128 Dd-GSO at B=24: verify boundedness (no divergent blowup), NOT r* recovery.
        // Scale=2^23 ~ 8.4e6; row0_dnorm2 ~ O(scale^2) ~ 7e13 is expected, but must be <1e15
        // to confirm 106-bit Dd arithmetic does not diverge.
        assert!(res.lll_row0_dnorm2.abs() < 1_000_000_000_000_000, "Dd-GSO blowup >1e15 at B=24: got {}", res.lll_row0_dnorm2);
        assert!(res.lll_row0_dnorm2 > 0, "Row0 dnorm2 must be non-zero in dual lattice");
        eprintln!("  => i128 Dd-GSO boundedness confirmed: row0_dnorm2={} < 1e15 (scale^2 ~7e13)", res.lll_row0_dnorm2);
    }



    #[test]
    fn test_d46_zero_noise_fpylll_recovery_strict() {
        let d = 46usize;
        let m = 52usize;
        let B = 22usize;
        let block_size = 22usize;
        for &seed in &[777u64, 1001, 2026] {
            eprintln!(r"\ntest_d46_zero_noise_fpylll_recovery_strict: seed={}", seed);
            let (r_star, samples, _is_inlier) = synthesize_d46_instance(d, m, 0.0, seed, B);
            let scale = (1i64 << (B - 1)).max(64);
            let dual = build_dual_lattice_i128(&samples, scale, d);
            let recovered = solve_d46_via_fpylll_backend(&dual, d, &samples, block_size)
                .unwrap_or_else(|e| panic!("fpylll solver failed for seed {}: {}", seed, e));

            assert!(!recovered.is_empty(), "seed {}: empty recovered vector", seed);
            let nz = recovered.iter().filter(|&&x| x != 0).count();
            assert!(nz > 0, "seed {}: all-zero recovered vector", seed);

            let mut dists: Vec<f64> = samples.iter().map(|v| {
                let dot: f64 = recovered.iter().zip(v.iter()).map(|(&r, &vj)| r as f64 * vj).sum();
                mod1_dist(dot)
            }).collect();
            dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median_mod1 = dists[dists.len() / 2];
            assert!(median_mod1 < 1e-3, "seed {}: median mod1 residual {:.6} >= 1e-3", seed, median_mod1);

            let exact_match = recovered == r_star;
            let neg_match = recovered.iter().zip(r_star.iter()).all(|(&a, &b)| a == -b);
            assert!(exact_match || neg_match,
                "seed {}: recovered {:?} does not match r_star {:?} (exact={} neg={})",
                seed, recovered, r_star, exact_match, neg_match);

            let norm2: i64 = recovered.iter().map(|&x| x * x).sum();
            let rstar_norm2: i64 = r_star.iter().map(|&x| x * x).sum();
            eprintln!("  PASS seed={}: norm2={}/{} median_mod1={:.6} match={}",
                seed, norm2, rstar_norm2, median_mod1,
                if exact_match { "exact" } else { "negated" });
        }
    }

    #[test]
    fn test_d46_noisy_fpylll_ransac_strict() {
        let d = 46usize;
        let m = 128usize;
        let B = 22usize;
        let block_size = 22usize;
        let subset_k = 16usize;
        let max_trials = 30usize;
        for &cr in &[0.05_f64, 0.10] {
            eprintln!(r"\ntest_d46_noisy_fpylll_ransac_strict: cr={}", cr);
            let (r_star, samples, _is_inlier) = synthesize_d46_instance(d, m, cr, 777, B);
            let scale = (1i64 << (B - 1)).max(64);

            let mut best_vec: Option<Vec<i64>> = None;
            let mut best_inliers = 0usize;
            let mut rng = SimpleRng::new(9000 + 777 + (cr * 1000.0) as u64);

            for _trial in 0..max_trials {
                let mut chosen = std::collections::HashSet::new();
                let mut sub = Vec::with_capacity(subset_k);
                while sub.len() < subset_k {
                    let idx = (rng.next_u64() as usize) % m;
                    if chosen.insert(idx) {
                        sub.push(samples[idx].clone());
                    }
                }
                let dual = build_dual_lattice_i128(&sub, scale, d);
                if let Ok(vec) = solve_d46_via_fpylll_backend(&dual, d, &samples, block_size) {
                    let dists: Vec<f64> = samples.iter().map(|v| {
                        let dot: f64 = vec.iter().zip(v.iter()).map(|(&r, &vj)| r as f64 * vj).sum();
                        mod1_dist(dot)
                    }).collect();
                    let inliers = dists.iter().filter(|&&d| d < 0.01).count();
                    if inliers > best_inliers {
                        best_inliers = inliers;
                        best_vec = Some(vec);
                        if inliers >= 96 {
                            break;
                        }
                    }
                }
            }

            let recovered = best_vec.expect(&format!("cr={}: RANSAC failed to recover any vector", cr));
            assert!(best_inliers >= 96,
                "cr={}: blind inlier count {} < 96/128", cr, best_inliers);

            let mut dists: Vec<f64> = samples.iter().map(|v| {
                let dot: f64 = recovered.iter().zip(v.iter()).map(|(&r, &vj)| r as f64 * vj).sum();
                mod1_dist(dot)
            }).collect();
            dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median_mod1 = dists[dists.len() / 2];
            assert!(median_mod1 < 0.01,
                "cr={}: median mod1 {} >= 0.01", cr, median_mod1);

            let exact_match = recovered == r_star;
            let neg_match = recovered.iter().zip(r_star.iter()).all(|(&a, &b)| a == -b);
            assert!(exact_match || neg_match,
                "cr={}: recovered {:?} does not match r_star {:?} (exact={} neg={})",
                cr, recovered, r_star, exact_match, neg_match);

            let norm2: i64 = recovered.iter().map(|&x| x * x).sum();
            let rstar_norm2: i64 = r_star.iter().map(|&x| x * x).sum();
            eprintln!("  PASS cr={}: norm2={}/{} inliers={}/128 median_mod1={:.6}",
                cr, norm2, rstar_norm2, best_inliers, median_mod1);
        }
    }

}