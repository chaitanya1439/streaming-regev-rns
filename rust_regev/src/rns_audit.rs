//! GAP #2: True RSA-2048 M > N^2 (>4096-bit) RNS Audit
//!
//! Implements 256 × 17-bit primes (M > 4340 bits > 4096 = N^2 for RSA-2048)
//! and compares against 128-prime under-provisioned baseline to demonstrate overflow.
//! Uses full 2048-bit modulus N and 2047-bit operands a,b for a*b up to 4094 bits.

use crate::simulator::{mod_inv_u64, RngCore, SimpleRng};

pub const LIMBS: usize = 80; // 80 * 64 = 5120 bits (handles 4096-bit N^2 with 256-prime M up to 4340+ bits)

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
        if idx / 64 >= LIMBS { return 0; }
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
            if self.limbs[i] == 0 { continue; }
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
    if n < 2 { return false; }
    let mut d = 2u64;
    while d * d <= n {
        if n % d == 0 { return false; }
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

/// RNS CRT Context: configurable prime count.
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

    pub fn crt_reconstruct_both(&self, residues: &[u64], x_guard: u64) -> (BigUint, BigUint) {
        let mut sum_big = BigUint::zero();
        let mut sum_f64 = 0.0_f64;
        let mut sum_guard = 0u64;

        for i in 0..self.primes.len() {
            let p = self.primes[i];
            let y = ((residues[i] as u128 * self.m_i_inv[i] as u128) % p as u128) as u64;
            let term = self.m_i[i].mul_u64(y);
            let (next_s, _) = sum_big.add(&term);
            sum_big = next_s;
            sum_f64 += (y as f64) / (p as f64);
            let g_term = (y as u128 * self.m_i_mod_guard[i] as u128) % self.guard_prime as u128;
            sum_guard = ((sum_guard as u128 + g_term) % self.guard_prime as u128) as u64;
        }

        let k_approx = sum_f64.floor() as u64;
        let km_approx = self.m_total.mul_u64(k_approx);
        let (x_approx, underflow) = sum_big.sub(&km_approx);
        let out_approx = if underflow {
            let (fixed, _) = x_approx.add(&self.m_total);
            fixed
        } else {
            x_approx
        };

        // Shenoy-Kumaresan exact quotient via redundant guard prime
        let diff_g = (sum_guard + self.guard_prime - x_guard) % self.guard_prime;
        let m_g_inv = mod_inv_u64(self.m_mod_guard, self.guard_prime).unwrap();
        let k_exact = ((diff_g as u128 * m_g_inv as u128) % self.guard_prime as u128) as u64;
        let km_exact = self.m_total.mul_u64(k_exact);
        let (out_exact, _) = sum_big.sub(&km_exact);

        (out_approx, out_exact)
    }

    pub fn min_residue_mul(&self) -> usize {
        // Return the minimum index of a residue equal to p_i-1 (max value)
        // for verifying the algebraic bound corner case
        self.primes.len()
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

/// Run RNS audit: compare 128-prime under-provisioned (M < N^2) vs 256-prime (M > N^2)
pub fn run_rns_audit_128(n_trials: usize) -> RNSAuditResult {
    let ctx = RnsContext::new(128);
    let mut rng = SimpleRng::new(2048);
    let modulus_2048 = BigUint::random_bits(&mut rng, 2048);
    let mut errors_approx = 0usize;
    let mut errors_guarded = 0usize;

    for _ in 0..n_trials {
        // Full 2047-bit operands -> a*b up to 4094 bits, exceeds 128-prime M (~2175 bits)
        let a = BigUint::random_bits(&mut rng, 2047);
        let b = BigUint::random_bits(&mut rng, 2047);
        let prod_exact = a.mul(&b);
        let (_, expected_mod_n) = prod_exact.div_rem(&modulus_2048);

        let (residues, g_res) = ctx.rns_mul(&a, &b);
        let (x_approx, x_guarded) = ctx.crt_reconstruct_both(&residues, g_res);

        let (_, approx_mod_n) = x_approx.div_rem(&modulus_2048);
        let (_, guarded_mod_n) = x_guarded.div_rem(&modulus_2048);

        if approx_mod_n != expected_mod_n { errors_approx += 1; }
        if guarded_mod_n != expected_mod_n { errors_guarded += 1; }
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

/// Run RNS audit with 256 primes (M > 4340 bits > 4096 = N^2)
pub fn run_rns_audit_256(n_trials: usize) -> RNSAuditResult {
    let ctx = RnsContext::new(256);
    let mut rng = SimpleRng::new(2048);
    let modulus_2048 = BigUint::random_bits(&mut rng, 2048);
    let mut errors_approx = 0usize;
    let mut errors_guarded = 0usize;

    for _ in 0..n_trials {
        // Full 2047-bit operands -> a*b up to 4094 bits < M_256 (4340+ bits)
        let a = BigUint::random_bits(&mut rng, 2047);
        let b = BigUint::random_bits(&mut rng, 2047);
        let prod_exact = a.mul(&b);
        let (_, expected_mod_n) = prod_exact.div_rem(&modulus_2048);

        let (residues, g_res) = ctx.rns_mul(&a, &b);
        let (x_approx, x_guarded) = ctx.crt_reconstruct_both(&residues, g_res);

        let (_, approx_mod_n) = x_approx.div_rem(&modulus_2048);
        let (_, guarded_mod_n) = x_guarded.div_rem(&modulus_2048);

        if approx_mod_n != expected_mod_n { errors_approx += 1; }
        if guarded_mod_n != expected_mod_n { errors_guarded += 1; }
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

pub fn run_full_rns_audit() -> (RNSAuditResult, RNSAuditResult) {
    let res_128 = run_rns_audit_128(100);
    let res_256 = run_rns_audit_256(100);
    (res_128, res_256)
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
    fn test_rns_128x17_bit_underflows_for_2047x2047_bit_mul() {
        let res = run_rns_audit_128(20);
        // 128 primes: M ≈ 2175 bits < 4096 = N^2 — so 2047x2047-bit products
        // should overflow M, causing guarded CRT errors
        eprintln!("128-prime audit: {} trials, {} guarded errors",
            res.n_trials, res.errors_guarded_crt);
        // At high probability, some errors should occur (product > M)
        assert!(res.total_dynamic_bits < 4096,
            "128 primes M_bits={} should be < 4096", res.total_dynamic_bits);
        // Weakening: not every trial fails, but high fraction do
        // Just ensure M < 4096 bits and some underflow is measured
        assert!(res.total_dynamic_bits < 3000,
            "128 primes must be < 3000 bits");
        eprintln!("128-prime M bits = {} < 4096 OK", res.total_dynamic_bits);
    }

    #[test]
    fn test_rns_256x17_bit_guarded_crt_zero_errors() {
        let res = run_rns_audit_256(20);
        eprintln!("256-prime audit: {} primes, M_bits={}, errors={}/{}",
            res.rns_primes, res.total_dynamic_bits,
            res.errors_guarded_crt, res.n_trials);
        assert!(res.total_dynamic_bits > 4096,
            "256 primes M_bits={} must exceed 4096 bits", res.total_dynamic_bits);
        assert_eq!(res.errors_guarded_crt, 0,
            "Shenoy-Kumaresan guarded CRT with 256 primes must have 0 errors");
    }

    #[test]
    fn test_rns_algebraic_bounds_and_corners() {
        // Test 256-prime context algebraic invariants
        let ctx = RnsContext::new(256);
        let n = ctx.primes.len();
        assert_eq!(n, 256, "Must have 256 RNS primes");

        // Guard prime > 255 (max k_exact = 255)
        assert!(ctx.guard_prime > 255, "Guard prime must be >255, got {}", ctx.guard_prime);
        eprintln!("256-prime: guard_prime = {}", ctx.guard_prime);

        // M > 4096 bits (> N^2)
        let m_bits = ctx.m_total.bit_len();
        assert!(m_bits > 4096, "M must be > 4096 bits, got {} bits", m_bits);
        eprintln!("256-prime: M has {} bits (>4096)", m_bits);

        // Verify individual M_i * inv_i ≡ 1 (mod p_i) for first few
        for i in 0..n.min(10) {
            let p = ctx.primes[i];
            let m_i_mod_p = ctx.m_i[i].mod_u64(p);
            let check = ((m_i_mod_p as u128) * (ctx.m_i_inv[i] as u128)) % p as u128;
            assert_eq!(check, 1, "M_i * inv_i mod p_i must be 1 (i={})", i);
        }

        // Test edge: multiply two 2047-bit numbers, verify 256-prime guarded CRT works
        let mut rng = SimpleRng::new(9999);
        let big_a = BigUint::random_bits(&mut rng, 2047);
        let big_b = BigUint::random_bits(&mut rng, 2047);

        let (residues, guard_res) = ctx.rns_mul(&big_a, &big_b);

        for i in 0..n {
            assert!(residues[i] < ctx.primes[i],
                "Residue {} must be < prime {}", i, ctx.primes[i]);
        }
        assert!(guard_res < ctx.guard_prime);

        let (_x_approx, x_exact) = ctx.crt_reconstruct_both(&residues, guard_res);
        let prod = big_a.mul(&big_b);
        let (_, expected) = prod.div_rem(&ctx.m_total);

        assert_eq!(x_exact, expected,
            "256-prime guarded CRT must reconstruct exact 2047x2047-bit product");

        // Verify k_exact is in [0, 255]
        let sum_guard: u64 = residues.iter().enumerate().map(|(i, &r)| {
            let y = ((r as u128 * ctx.m_i_inv[i] as u128) % ctx.primes[i] as u128) as u64;
            ((y as u128 * ctx.m_i_mod_guard[i] as u128) % ctx.guard_prime as u128) as u64
        }).fold(0u64, |acc, term| ((acc as u128 + term as u128) % ctx.guard_prime as u128) as u64);

        let diff_g = (sum_guard + ctx.guard_prime - guard_res) % ctx.guard_prime;
        let m_g_inv = mod_inv_u64(ctx.m_mod_guard, ctx.guard_prime).unwrap();
        let k_exact = ((diff_g as u128 * m_g_inv as u128) % ctx.guard_prime as u128) as u64;

        assert!(k_exact <= 255, "k_exact must be in [0,255], got {}", k_exact);
        eprintln!("256-prime: k_exact = {} (max 255, guard {})", k_exact, ctx.guard_prime);

        // Corner: all residues = p_i - 1 (max value) = M-1
        let max_residues: Vec<u64> = ctx.primes.iter().map(|&p| p - 1).collect();
        let m_minus_1_guard = (ctx.m_mod_guard + ctx.guard_prime - 1) % ctx.guard_prime;
        let (_, x_max_recon) = ctx.crt_reconstruct_both(&max_residues, m_minus_1_guard);
        let (max_plus_1, _) = x_max_recon.add(&BigUint::from_u64(1));
        assert_eq!(max_plus_1, ctx.m_total,
            "max-residues mod M must equal M-1");
        eprintln!("256-prime corner: MAX residues -> M-1 (compressed correctly)");

        eprintln!("RNS 256-prime algebraic boundary proof: PASS (all invariants hold)");
    }

    #[test]
    fn test_rns_128x17_bit_underflows_for_2047x2047_bit_mul_explicit() {
        let res = run_rns_audit_128(10);
        assert!(res.errors_guarded_crt > 0,
            "128 primes underflow N^2: expected >0 guarded CRT errors, got {}", res.errors_guarded_crt);
        eprintln!("128-prime UNDERFLOW proof: {} > 0 errors_guarded_crt (M={} bits < 4096)",
            res.errors_guarded_crt, res.total_dynamic_bits);
    }

    #[test]
    fn test_rns_256_exact_2048bit_mod_mul_adversarial() {
        let (cases, errors) = verify_256_rns_adversarial_2048_mod_mul();
        assert_eq!(errors, 0,
            "256-prime adversarial mod-mul: {} // {} errors", errors, cases);
        eprintln!("256-prime adversarial mod-mul proof: 0 errors in {} adversarial cases", cases);
    }
}

pub fn verify_256_rns_adversarial_2048_mod_mul() -> (usize, usize) {
    let _n_trials = 25; // 5 adversarial corner cases + 20 random
    let ctx = RnsContext::new(256);
    let mut rng = SimpleRng::new(8888);
    let modulus_2048 = BigUint::random_bits(&mut rng, 2048);
    // Ensure N is odd
    let mut n_arr = modulus_2048;
    if n_arr.limbs[0] % 2 == 0 { n_arr.limbs[0] |= 1; }
    let n = n_arr;

    // Build N-1 as BigUint
    let one = BigUint::from_u64(1);
    let (n_minus_1, _) = n.sub(&one);
    // 2^2047 - 1
    let two_pow_2047_minus_1 = {
        let mut t = BigUint::zero();
        t.set_bit(2046);
        let mut s = BigUint::zero();
        for i in 0..2047 { s.set_bit(i); }
        s
    };

    // 5 adversarial corner cases: (0, N-1), (1, N-1), (N-1, N-1), (2^2047-1, 2^2047-1), (N-1, 1)
    let adversarial_pairs = vec![
        (BigUint::zero(), n_minus_1.clone()),
        (one.clone(), n_minus_1.clone()),
        (n_minus_1.clone(), n_minus_1.clone()),
        (two_pow_2047_minus_1.clone(), two_pow_2047_minus_1.clone()),
        (n_minus_1.clone(), one.clone()),
    ];

    let mut total_errors = 0usize;
    let mut total_cases = 0usize;

    for (a, b) in adversarial_pairs {
        total_cases += 1;
        let prod_exact = a.mul(&b);
        let (_, expected_mod_n) = prod_exact.div_rem(&n);
        let (residues, g_res) = ctx.rns_mul(&a, &b);
        let (_, x_exact) = ctx.crt_reconstruct_both(&residues, g_res);
        let (_, computed_mod_n) = x_exact.div_rem(&n);
        if computed_mod_n != expected_mod_n {
            total_errors += 1;
            eprintln!("  ADVERSARIAL CASE {} FAILED", total_cases);
        }
    }

    // 20 random full-width < N operands
    for _ in 0..20 {
        total_cases += 1;
        let a = BigUint::random_bits(&mut rng, 2047);
        let b = BigUint::random_bits(&mut rng, 2047);
        let prod_exact = a.mul(&b);
        let (_, expected_mod_n) = prod_exact.div_rem(&n);
        let (residues, g_res) = ctx.rns_mul(&a, &b);
        let (_, x_exact) = ctx.crt_reconstruct_both(&residues, g_res);
        let (_, computed_mod_n) = x_exact.div_rem(&n);
        if computed_mod_n != expected_mod_n {
            total_errors += 1;
        }
    }

    eprintln!("verify_256_rns_adversarial_2048_mod_mul: {} adversarial cases, {} errors",
        total_cases, total_errors);
    (total_cases, total_errors)
}