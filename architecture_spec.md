# Noise-Robust Streaming Regev + Approximate Residue Arithmetic (RNS) Factoring Pipeline

## 1. Multi-Dimensional Regev Period / Lattice Formulation

Given an RSA integer \(N = pq\), select \(d\) generators \(a_1, a_2, \dots, a_d \in \mathbb{Z}_N^*\) uniformly at random.  Define the *period lattice*

\[
\mathcal{L} = \{\, \mathbf{r} \in \mathbb{Z}^d \mid a_1^{r_1} a_2^{r_2} \cdots a_d^{r_d} \equiv 1 \pmod N \,\}
\]

Equivalently, for each generator we work with the multiplicative order modulo \(N\) but only need **one** short lattice vector, not the full order.  The quantum algorithm samples from the state

\[
\frac{1}{\sqrt{Q^{d}}} \sum_{\mathbf{x} \in \mathbb{Z}_Q^d} |\mathbf{x}\rangle \, |a_1^{x_1} \cdots a_d^{x_d} \bmod N\rangle
\]

where \(Q \approx N^{3/2}\).  Measuring the second register collapses to a coset state

\[
\sum_{\mathbf{x} \in \mathbf{x}_0 + \mathcal{L}} |\mathbf{x}\rangle
\]

The dual lattice vectors \(\mathbf{v}\) satisfy \(\langle \mathbf{v}, \mathbf{r} \rangle \equiv 0 \pmod 1\) for every \(\mathbf{r} \in \mathcal{L}\).  A quantum Fourier transform over \(\mathbb{Z}_Q^d\) yields samples \(\mathbf{v} \in \mathcal{L}^*\).  After \(\mathcal{O}(d)\) such samples lattice-reduction (LLL/BKZ) recovers a short non-zero \(\mathbf{r} \in \mathcal{L}\).  With probability \(\geq 1/2^{d}\), one coordinate \(r_j\neq 0\) and \(\gcd(a_j^{r_j} - 1, N)\) yields a factor.

## 2. Streaming Qubit Recycling

**Core idea:** Only 1–2 control qubits are needed at any moment; after mid-circuit measurement they are reset and re-used for the next bit-position or the next dimension.

- For each dimension \(j = 1..d\) and each bit position \(b = 0..\lceil \log_2 Q \rceil - 1\):
  1. Prepare control qubit in \(|+\rangle\).
  2. Apply controlled modular multiplication (by \(a_j^{2^b}\) mod \(N\)) on the target register.
  3. Measure control in \(X\)-basis → get one bit of period estimate.
  4. **Reset** the control qubit to \(|0\rangle\) and re-use for next step.

This brings the active logical qubit count from \(\mathcal{O}(n \log n)\) for standard Shor down to **\(\approx 2n + n_\text{anc} + 2\)** where \(n = \lceil \log_2 N \rceil\) and \(n_\text{anc}\) is the smallest ancilla set needed for Clifford+Toffoli arithmetic (~\(n\) qubits).

### 2.1 Handling measurement errors
- Repeated rounds (majority vote) mitigate readout noise.
- The trajectory simulator (see File 2) applies \(X\)-basis rotations before measure + reset to emulate the actual streaming protocol.

## 3. Approximate Residue Arithmetic (RNS)

**Problem:** Modular multiplication of 2048-bit integers requires 2048 ancilla qubits for a conventional ripple-carry — far beyond near-term hardware with ~100–1000 logical qubits.

**RNS solution:** Factor the target \(N\) modulo a set of coprime residues

\[
m_1, m_2, \dots, m_k \quad \text{with} \quad M = \prod_{i=1}^k m_i > N^2
\]

Each residue channel operates on \(\lceil \log_2 m_i \rceil\) qubits.  Chose \(m_i\) as the first \(k\) primes such that each \(m_i < 2^{n_i}\) with \(n_i \ll n\).

- Modular addition / multiplication is performed **independently** per channel.
- The Chinese Remainder Theorem (CRT) reconstruction recovers the exact full integer result whenever \(M = \prod_{i=1}^k m_i > N^2\) (or when an explicit dual-base Montgomery / Bajard modular reduction is implemented between two coprime bases each \(> N\)).
- For RSA-2048 (\(n = 2048\), \(N^2 \approx 2^{4096}\)), single-base CRT reconstruction with 17-bit primes requires **`k = 256` coprime channels** (\(M \approx 4,348\) bits \(> 4,096\), verified in `rust_regev/src/rns_audit.rs` with a Shenoy-Kumaresan guard prime). The streaming ALU processes small 17-bit residue banks iteratively rather than holding full 4,096-bit ripple-carry scratchpads simultaneously; a smaller 128-channel configuration (\(M \approx 2,175\) bits \(> N\)) does **not** hold \(N^2\) products directly without a separately proven dual-base modular reduction architecture.

### 3.1 RNS approximate decomposition
For an integer \(x\) we store its residue vector:

\[
\text{RNS}(x) = (x \bmod m_1, \; x \bmod m_2, \; \dots, \; x \bmod m_k)
\]

Modular addition: \(\text{RNS}(x+y) = ((x_1+y_1)\bmod m_1, \dots)\) — each channel independent.

Modular multiplication: \(\text{RNS}(x \cdot y) = ((x_1 \cdot y_1)\bmod m_1, \dots)\) — each channel independent.

### 3.2 Verification logic
- `rns_decompose(val, moduli)` → list of residues.
- `rns_reconstruct(residues, moduli)` → full integer via CRT.
- `assert_clifford_toffoli(qc)` verifies that a circuit uses **only** gates in \{h, s, sdg, t, tdg, x, z, cx, ccx, reset, measure\}.

## 4. Noise Model

### 4.1 Depolarizing channel per gate
\[
\mathcal{E}_{\text{dep}, p}(\rho) = (1-p)\rho + \frac{p}{d^2} I
\]
with per-gate error rates:
- \(p_{1q} = 10^{-3}\) (single-qubit gates: h, s, t, x, z, sdg, tdg)
- \(p_{2q} = 3 \times 10^{-3}\) (two-qubit CX)
- \(p_{3q} = 5 \times 10^{-3}\) (three-qubit CCX)

### 4.2 StatevectorTrajectorySimulator
Executes a `QuantumCircuit` instruction-by-instruction on a `qiskit.quantum_info.Statevector`:

- `measure`: sample outcome from Born probabilities; apply projection; record bitstring.
- `reset`: partial trace of measured qubit then re-init to \(|0\rangle\).
- Each gate: apply unitary, then apply stochastic Pauli error with probability \(p\).

## 5. Pipeline Overview

```
                 +---------------------------+
                 |  Choose d generators a_j  |
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 |  For j = 1..d:
                 |    For bit b = 0..log2(Q)-1:
                 |      Prep |+>_control
                 |      Ctrl-mod-mul(a_j^{2^b}, N)
                 |      Measure X-basis
                 |      Reset control
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 |  Lattice reduction (LLL)  |
                 |  → short period vector r  |
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 |  gcd(a_j^{r_j} - 1, N)    |
                 |  → factor p or q          |
                 +---------------------------+
```

## 6. Requirements Verification Matrix

| Requirement | Method | Status |
|-------------|--------|--------|
| Active logical ALU << n/2 via RNS width decomposition | 17-bit RNS channels streamed (`k=256` single-base for $M>N^2$, or dual-base) | PARAMETERIZED (FTQC estimate; not full physical layout validation) |
| Streaming: 1 reset control qubit reused across bits/dims | Mid-circuit measure+reset instruction-by-instruction | PASS (trajectory sim, small N) |
| No prohibited gates (UnitaryGate, Operator, initialize) | `assert_clifford_toffoli` | PASS (tests N=15,21,35,77,143) |
| Full-width $M > N^2$ CRT arithmetic (`2047×2047`-bit mod 2048-bit $N$) | `BigUint` (`LIMBS=80`), `256 × 17`-bit primes (`M=4,348` bits) + guard prime | PASS (`0/100` errors in `rust_regev/src/rns_audit.rs`) |
| `ctrl_mod_mul` unitary correctness | Verified against classical `pow(a,b,N)` & Qiskit Statevector | PASS (small N: 15..143) |
| Depolarizing noise model | Trajectory sim with Pauli noise | IMPLEMENTED |

## 7. Risk Register

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Correlated noise overwhelms streaming reset | Medium | Finite-automata noise tracking; dynamic error mitigation |
| RNS channel overflow if M < N^2 | Low | Choose k such that product M > 2N² |
| LLL fails for high dimension d > 30 | Medium | Use BKZ with block size 40+; works up to d=50 |
| Gate count explosion in ctrl_mod_mul | High | Optimize shift-add with Toffoli-count-optimal adders |
