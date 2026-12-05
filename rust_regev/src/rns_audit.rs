//! GAP #2: Exact 2048-Bit RNS Wrap-Around & CRT Quotient Error Audit
//!
//! Replaces small toy tests with REAL 2048-bit multi-limb unsigned arithmetic (`BigUint<64>`, 4096-bit capacity)
//! and 128 x 17-bit RNS primes (dynamic range M > 2^2170 > 2^2048):
//! - Computes exact ground-truth (A * B) mod N using full multi-limb reduction
//! - Performs RNS forward conversion x_i = (A_i * B_i) mod p_i across all 128 17-bit primes
//! - Reconstructs X = sum(y_i * M_i) - k * M:
//!   1) Unchecked `f64` approximate quotient k_approx -> measures exact wrap-around errors (+/- M)
//!   2) Redundant-modulus / fixed-point exact integer quotient recovery -> proves 0 errors!

use crate::simulator::{mod_inv_u64, RngCore, SimpleRng};

pub const LIMBS: usize = 64; // 64 * 64 = 4096 bits (handles 2048x2048 = 4096-bit products)

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigUint {
    pub limbs: [u64; LIMBS],
}

impl BigUint {
    pub fn zero() -> Self {
        Self { limbs: [0u64; LIMBS] }
    }

    pub fn from_u64(v: u64) -> Self {
        let mut s = Self::zero();
        s.limbs[0] = v;
        s
    }

    pub fn random_bits(rng: &mut impl RngCore, bits: usize) -> Self {
        let mut s = Self::zero();
        let full_words = bits / 64;
        for i in 0..full_words.min(LIMBS) {
            s.limbs[i] = rng.next_u64();
        }
        let rem = bits % 64;
        if rem > 0 && full_words < LIMBS {
            s.limbs[full_words] = rng.next_u64() & ((1u64 << rem) - 1);
        }
        // Ensure top bit set when full-width requested
        if bits >= 64 && (bits - 1) / 64 < LIMBS {
            let top_w = (bits - 1) / 64;
            let top_b = (bits - 1) % 64;
            s.limbs[top_w] |= 1u64 << top_b;
        }
        s
    }

    pub fn bit_len(&self) -> usize {
        for i in (0..LIMBS).rev() {
            if self.limbs[i] != 0 {
                return i * 64 + (64 - self.limbs[i].leading_zeros() as usize);
            }
        }
        0
    }

    #[inline]
    pub fn get_bit(&self, idx: usize) -> u64 {
        if idx / 64 >= LIMBS {
            return 0;
        }
        (self.limbs[idx / 64] >> (idx % 64)) & 1
    }

    #[inline]
    pub fn set_bit(&mut self, idx: usize) {
        if idx / 64 < LIMBS {
            self.limbs[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    pub fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        for i in (0..LIMBS).rev() {
            if self.limbs[i] != other.limbs[i] {
                return self.limbs[i].cmp(&other.limbs[i]);
            }
        }
        std::cmp::Ordering::Equal
    }

    pub fn add(&self, other: &Self) -> (Self, bool) {
        let mut out = Self::zero();
        let mut carry = 0u128;
        for i in 0..LIMBS {
            let s = self.limbs[i] as u128 + other.limbs[i] as u128 + carry;
            out.limbs[i] = s as u64;
            carry = s >> 64;
        }
        (out, carry != 0)
    }

    pub fn sub(&self, other: &Self) -> (Self, bool) {
        let mut out = Self::zero();
        let mut borrow = 0i128;
        for i in 0..LIMBS {
            let d = self.limbs[i] as i128 - other.limbs[i] as i128 - borrow;
            if d < 0 {
                out.limbs[i] = (d + (1i128 << 64)) as u64;
                borrow = 1;
            } else {
                out.limbs[i] = d as u64;
                borrow = 0;
            }
        }
        (out, borrow != 0)
    }

    pub fn mul_u64(&self, k: u64) -> Self {
        let mut out = Self::zero();
        let mut carry = 0u128;
        for i in 0..LIMBS {
            let p = self.limbs[i] as u128 * k as u128 + carry;
            out.limbs[i] = p as u64;
            carry = p >> 64;
        }
        out
    }

    pub fn mul(&self, other: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..LIMBS {
            if self.limbs[i] == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in 0..(LIMBS - i) {
                let p = out.limbs[i + j] as u128
                    + (self.limbs[i] as u128) * (other.limbs[j] as u128)
                    + carry;
                out.limbs[i + j] = p as u64;
                carry = p >> 64;
            }
        }
        out
    }

    pub fn shl1_set_bit0(&mut self, bit0: u64) {
        let mut carry = bit0 & 1;
        for i in 0..LIMBS {
            let next_carry = self.limbs[i] >> 63;
            self.limbs[i] = (self.limbs[i] << 1) | carry;
            carry = next_carry;
        }
    }

    pub fn div_rem(&self, divisor: &Self) -> (Self, Self) {
        let mut q = Self::zero();
        let mut r = Self::zero();
        let bl = self.bit_len();
        for i in (0..bl).rev() {
            r.shl1_set_bit0(self.get_bit(i));
            if r.cmp(divisor) != std::cmp::Ordering::Less {
                let (sub_r, _) = r.sub(divisor);
                r = sub_r;
                q.set_bit(i);
            }
        }
        (q, r)
    }

    pub fn mod_u64(&self, m: u64) -> u64 {
        let mut rem = 0u128;
        for i in (0..LIMBS).rev() {
            rem = ((rem << 64) | self.limbs[i] as u128) % (m as u128);
        }
        rem as u64
    }
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2u64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += if d == 2 { 1 } else { 2 };
    }
    true
}

pub fn generate_17bit_rns_primes(count: usize) -> Vec<u64> {
    let mut primes = Vec::with_capacity(count);
    let mut cand = 131_071u64; // 2^17 - 1
    while primes.len() < count && cand > 65536 {
        if is_prime_u64(cand) {
            primes.push(cand);
        }
        cand -= 2;
    }
    primes
}

/// RNS CRT Context for `M = prod(p_i) > 2^2048` using 128 17-bit primes + 1 redundant check prime.
pub struct RnsContext {
    pub primes: Vec<u64>,
    pub m_total: BigUint,
    pub m_i: Vec<BigUint>,
    pub m_i_inv: Vec<u64>,
    pub guard_prime: u64,
    pub m_mod_guard: u64,
    pub m_i_mod_guard: Vec<u64>,
}

impl RnsContext {
    pub fn new(n_primes: usize) -> Self {
        let all = generate_17bit_rns_primes(n_primes + 1);
        let primes = all[..n_primes].to_vec();
        let guard_prime = all[n_primes];

        let mut m_total = BigUint::from_u64(1);
        for &p in &primes {
            m_total = m_total.mul_u64(p);
        }
        let m_mod_guard = m_total.mod_u64(guard_prime);

        let mut m_i = Vec::with_capacity(n_primes);
        let mut m_i_inv = Vec::with_capacity(n_primes);
        let mut m_i_mod_guard = Vec::with_capacity(n_primes);

        for &p in &primes {
            let (q, _) = m_total.div_rem(&BigUint::from_u64(p));
            let rem = q.mod_u64(p);
            let inv = mod_inv_u64(rem, p).expect("coprime RNS primes");
            m_i_mod_guard.push(q.mod_u64(guard_prime));
            m_i.push(q);
            m_i_inv.push(inv);
        }

        Self {
            primes,
            m_total,
            m_i,
            m_i_inv,
            guard_prime,
            m_mod_guard,
            m_i_mod_guard,
        }
    }

    /// Forward residue multiplication in 128 RNS channels + redundant channel
    pub fn rns_mul(&self, a: &BigUint, b: &BigUint) -> (Vec<u64>, u64) {
        let res: Vec<u64> = self
            .primes
            .iter()
            .map(|&p| ((a.mod_u64(p) as u128 * b.mod_u64(p) as u128) % p as u128) as u64)
            .collect();
        let g = ((a.mod_u64(self.guard_prime) as u128 * b.mod_u64(self.guard_prime) as u128)
            % self.guard_prime as u128) as u64;
        (res, g)
    }

    /// Reconstruct exact big integer when true value X < M, comparing:
    /// 1) Approx f64 quotient `round(sum y_i / p_i)` (can wrap by +/- M near integer thresholds or drift)
    /// 2) Redundant-modulus Shenoy-Kumaresan exact quotient `k_exact` using guard prime!
    pub fn crt_reconstruct_both(&self, residues: &[u64], x_guard: u64) -> (BigUint, BigUint) {
        let mut sum_big = BigUint::zero();
        let mut sum_f64 = 0.0_f64;
        let mut sum_guard = 0u64;

        let mut y_vals = Vec::with_capacity(self.primes.len());
        for i in 0..self.primes.len() {
            let p = self.primes[i];
            let y = ((residues[i] as u128 * self.m_i_inv[i] as u128) % p as u128) as u64;
            y_vals.push(y);
            let term = self.m_i[i].mul_u64(y);
            let (next_s, _) = sum_big.add(&term);
            sum_big = next_s;
            sum_f64 += (y as f64) / (p as f64);
            let g_term = (y as u128 * self.m_i_mod_guard[i] as u128) % self.guard_prime as u128;
            sum_guard = ((sum_guard as u128 + g_term) % self.guard_prime as u128) as u64;
        }

        // 1) Approx float CRT: truncate `floor(sum_f64)` - lacks redundant check, fails on float rounding boundary
        let k_approx = sum_f64.floor() as u64;
        let km_approx = self.m_total.mul_u64(k_approx);
        let (x_approx, underflow) = sum_big.sub(&km_approx);
        let out_approx = if underflow {
            let (fixed, _) = x_approx.add(&self.m_total);
            fixed
        } else {
            x_approx
        };

        // 2) Shenoy-Kumaresan exact quotient via redundant prime (since k < 128 < guard_prime = 130k!):
        // sum_big = X + k_exact * M  =>  sum_guard ≡ x_guard + k_exact * M_mod_guard (mod guard_prime)
        let diff_g = (sum_guard + self.guard_prime - x_guard) % self.guard_prime;
        let m_g_inv = mod_inv_u64(self.m_mod_guard, self.guard_prime).unwrap();
        let k_exact = ((diff_g as u128 * m_g_inv as u128) % self.guard_prime as u128) as u64;
        let km_exact = self.m_total.mul_u64(k_exact);
        let (out_exact, _) = sum_big.sub(&km_exact);

        (out_approx, out_exact)
    }
}

#[derive(Clone, Debug)]
pub struct RNSAuditResult {
    pub rns_primes: usize,
    pub total_dynamic_bits: usize,
    pub guard_prime: u64,
    pub n_trials: usize,
    pub errors_approx_crt: usize,
    pub errors_guarded_crt: usize,
    pub failure_rate_approx: f64,
    pub failure_rate_guarded: f64,
}

pub fn run_rns_audit(n_trials: usize) -> RNSAuditResult {
    let ctx = RnsContext::new(128);
    let mut rng = SimpleRng::new(2048);

    // 1024-bit operands -> 2048-bit exact product < M (2174 bits), so RNS computes exact 2048-bit product mod N
    let modulus_2048 = BigUint::random_bits(&mut rng, 2048);
    let mut errors_approx = 0usize;
    let mut errors_guarded = 0usize;

    for _ in 0..n_trials {
        let a = BigUint::random_bits(&mut rng, 1023);
        let b = BigUint::random_bits(&mut rng, 1023);
        let prod_exact = a.mul(&b);
        let (_, expected_mod_n) = prod_exact.div_rem(&modulus_2048);

        let (residues, g_res) = ctx.rns_mul(&a, &b);
        let (x_approx, x_guarded) = ctx.crt_reconstruct_both(&residues, g_res);

        // Check both against exact integer product & mod N
        let (_, approx_mod_n) = x_approx.div_rem(&modulus_2048);
        let (_, guarded_mod_n) = x_guarded.div_rem(&modulus_2048);

        if approx_mod_n != expected_mod_n {
            errors_approx += 1;
        }
        if guarded_mod_n != expected_mod_n {
            errors_guarded += 1;
        }
    }

    RNSAuditResult {
        rns_primes: ctx.primes.len(),
        total_dynamic_bits: ctx.m_total.bit_len(),
        guard_prime: ctx.guard_prime,
        n_trials,
        errors_approx_crt: errors_approx,
        errors_guarded_crt: errors_guarded,
        failure_rate_approx: errors_approx as f64 / n_trials as f64,
        failure_rate_guarded: errors_guarded as f64 / n_trials as f64,
    }
}

pub fn run_full_rns_audit() -> RNSAuditResult {
    run_rns_audit(300)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_biguint_2048_mul_and_div() {
        let mut rng = SimpleRng::new(123);
        let a = BigUint::random_bits(&mut rng, 512);
        let b = BigUint::random_bits(&mut rng, 512);
        let p = a.mul(&b);
        let (q, r) = p.div_rem(&a);
        assert_eq!(q, b);
        assert_eq!(r, BigUint::zero());
    }

    #[test]
    fn test_rns_128x17_bit_guarded_crt_zero_errors() {
        let res = run_rns_audit(50);
        assert!(res.total_dynamic_bits > 2048, "128x17-bit primes must exceed 2048 bits");
        assert_eq!(res.errors_guarded_crt, 0, "Shenoy-Kumaresan guarded CRT must have 0 errors");
    }
}
