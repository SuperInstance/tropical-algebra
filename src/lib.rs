//! # tropical-semiring
//!
//! The max-plus (tropical) semiring: scalars, matrices, the tropical
//! eigenvalue (maximum cycle mean), tropical polynomials and their roots,
//! and tropical rational maps.
//!
//! In the **tropical semiring** (ℝ ∪ {−∞}, ⊕, ⊗):
//! - `a ⊕ b = max(a, b)`  (tropical addition, identity −∞)
//! - `a ⊗ b = a + b`      (tropical multiplication, identity 0)
//!
//! ## Exact statements (what is and is not claimed)
//!
//! - A tropical polynomial `p(x) = max_k (c_k + k·x)` is a convex
//!   piecewise-linear function; its **roots** are the corners where the
//!   maximizing term changes, counted with multiplicity (the slope jump).
//! - A tropical rational map `f(x) = p(x) − q(x)` is a difference of two
//!   convex piecewise-linear functions. [`TropicalRational::from_relu`]
//!   represents exactly a **scalar chain** `x ↦ max(0, x + w₁) ↦
//!   max(0, · + w₂) ↦ …`. It does **not** represent a general multivariate
//!   ReLU network; that equivalence needs the multivariate theory and is
//!   out of scope for this crate.
//! - The tropical eigenvalue of a matrix is its maximum cycle mean. A
//!   matrix with no finite directed cycle (e.g. the all-−∞ matrix) has
//!   eigenvalue −∞, not 0.
//!
//! Entries must be finite or −∞; NaN and +∞ are rejected by constructors
//! and by the operations that read matrix data.

use std::fmt;

fn check_entry(v: f64) {
    assert!(
        v.is_finite() || v == f64::NEG_INFINITY,
        "tropical entries must be finite or -inf, got {v}"
    );
}

/// A wrapped `f64` in the max-plus semiring. Finite or −∞.
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
pub struct Tropical(pub f64);

impl Tropical {
    /// Additive identity: −∞.
    pub const ZERO: Tropical = Tropical(f64::NEG_INFINITY);
    /// Multiplicative identity: 0.
    pub const ONE: Tropical = Tropical(0.0);

    /// # Panics
    /// If `v` is NaN or +∞ (not elements of the semiring).
    #[inline]
    pub fn new(v: f64) -> Self {
        check_entry(v);
        Tropical(v)
    }

    #[inline]
    pub fn value(self) -> f64 {
        self.0
    }
}

impl fmt::Display for Tropical {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == f64::NEG_INFINITY {
            write!(f, "ε")
        } else {
            write!(f, "{}", self.0)
        }
    }
}

/// Tropical addition: `max(a, b)`.
#[inline]
pub fn tropical_add(a: Tropical, b: Tropical) -> Tropical {
    Tropical(a.0.max(b.0))
}

/// Tropical multiplication: `a + b` (−∞ ⊗ a = −∞ for finite a).
#[inline]
pub fn tropical_multiply(a: Tropical, b: Tropical) -> Tropical {
    Tropical(a.0 + b.0)
}

impl std::ops::Add for Tropical {
    type Output = Tropical;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        tropical_add(self, rhs)
    }
}

impl std::ops::Mul for Tropical {
    type Output = Tropical;
    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        tropical_multiply(self, rhs)
    }
}

/// An `n × n` matrix over the tropical semiring. `data[i][j]` is the
/// weight of edge `i → j`; −∞ means no edge.
#[derive(Clone, Debug, PartialEq)]
pub struct TropicalMatrix {
    pub n: usize,
    pub data: Vec<Vec<f64>>,
}

impl TropicalMatrix {
    /// `n × n` matrix filled with −∞ (no edges).
    pub fn zeros(n: usize) -> Self {
        TropicalMatrix {
            n,
            data: vec![vec![f64::NEG_INFINITY; n]; n],
        }
    }

    /// `n × n` tropical identity (0 on diagonal, −∞ elsewhere).
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for (i, row) in m.data.iter_mut().enumerate() {
            row[i] = 0.0;
        }
        m
    }

    /// From a flat row-major slice of length exactly `n * n`.
    ///
    /// # Panics
    /// On length mismatch or NaN/+∞ entries.
    pub fn from_slice(n: usize, data: &[f64]) -> Self {
        assert_eq!(
            data.len(),
            n * n,
            "from_slice: expected {} entries for {n}x{n}, got {}",
            n * n,
            data.len()
        );
        let mut mat = Self::zeros(n);
        for i in 0..n {
            for j in 0..n {
                check_entry(data[i * n + j]);
                mat.data[i][j] = data[i * n + j];
            }
        }
        mat
    }

    fn validate(&self) {
        assert_eq!(self.data.len(), self.n, "matrix data row count != n");
        for row in &self.data {
            assert_eq!(row.len(), self.n, "matrix data is not square");
            for &v in row {
                check_entry(v);
            }
        }
    }

    /// Tropical matrix–vector product: `(M ⊗ v)[i] = max_j (M[i][j] + v[j])`.
    ///
    /// # Panics
    /// If `v.len() != self.n`.
    pub fn mul_vec(&self, v: &[f64]) -> Vec<f64> {
        self.validate();
        assert_eq!(v.len(), self.n, "mul_vec: vector length != matrix size");
        self.data
            .iter()
            .map(|row| {
                row.iter()
                    .zip(v.iter())
                    .map(|(m, x)| m + x)
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .collect()
    }

    /// Element-wise max (tropical matrix addition) of two matrices.
    ///
    /// # Panics
    /// If the sizes differ.
    pub fn hadamard_max(&self, other: &Self) -> Self {
        assert_eq!(self.n, other.n, "hadamard_max: size mismatch");
        let mut m = Self::zeros(self.n);
        for i in 0..self.n {
            for j in 0..self.n {
                m.data[i][j] = self.data[i][j].max(other.data[i][j]);
            }
        }
        m
    }
}

impl fmt::Display for TropicalMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in &self.data {
            for (j, v) in row.iter().enumerate() {
                if *v == f64::NEG_INFINITY {
                    write!(f, "ε")?;
                } else {
                    write!(f, "{v}")?;
                }
                if j + 1 < self.n {
                    write!(f, "\t")?;
                }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// Tropical matrix multiplication: `(A ⊗ B)[i][j] = max_k (A[i][k] + B[k][j])`.
///
/// In graph terms this is the **longest**-path (max-plus) product:
/// `(A ⊗ B)[i][j]` is the maximum weight of a two-edge path `i → k → j`.
///
/// # Panics
/// If the sizes differ.
pub fn tropical_matmul(a: &TropicalMatrix, b: &TropicalMatrix) -> TropicalMatrix {
    assert_eq!(a.n, b.n, "tropical_matmul: size mismatch");
    a.validate();
    b.validate();
    let n = a.n;
    let mut c = TropicalMatrix::zeros(n);
    for i in 0..n {
        for j in 0..n {
            let mut best = f64::NEG_INFINITY;
            for k in 0..n {
                let s = a.data[i][k] + b.data[k][j];
                if s > best {
                    best = s;
                }
            }
            c.data[i][j] = best;
        }
    }
    c
}

/// Compute `M^p` by repeated tropical squaring. `M^0` is the identity.
pub fn tropical_pow(m: &TropicalMatrix, mut p: usize) -> TropicalMatrix {
    let mut result = TropicalMatrix::identity(m.n);
    let mut base = m.clone();
    while p > 0 {
        if p & 1 == 1 {
            result = tropical_matmul(&result, &base);
        }
        p >>= 1;
        if p > 0 {
            base = tropical_matmul(&base, &base);
        }
    }
    result
}

/// Truncated Kleene star `I ⊕ M ⊕ M² ⊕ … ⊕ M^(n−1)`.
///
/// For a matrix whose maximum cycle mean is ≤ 0 this equals the full
/// Kleene star (longer paths never improve on a simple path); for
/// positive cycle mean the infinite star diverges and this truncation
/// is the defined, finite object.
pub fn kleene_star(m: &TropicalMatrix) -> TropicalMatrix {
    let n = m.n;
    let mut star = TropicalMatrix::identity(n);
    let mut power = TropicalMatrix::identity(n);
    for _ in 1..n {
        power = tropical_matmul(&power, m);
        star = star.hadamard_max(&power);
    }
    star
}

/// The **tropical eigenvalue**: the maximum cycle mean of `M`.
///
/// Exact via `λ = max_{1≤p≤n} max_i (M^p)[i][i] / p` (every directed
/// cycle contains a simple cycle of length ≤ n with at least its mean).
/// Returns −∞ when `M` has no finite directed cycle — including the
/// all-−∞ matrix and the empty matrix. (An earlier version returned
/// 0.0 in that case; that was wrong: 0 is the eigenvalue of the
/// identity, not of an acyclic graph.)
pub fn tropical_eigenvalue(m: &TropicalMatrix) -> f64 {
    m.validate();
    let n = m.n;
    if n == 0 {
        return f64::NEG_INFINITY;
    }
    let mut best = f64::NEG_INFINITY;
    let mut power = m.clone();
    for p in 1..=n {
        for (i, row) in power.data.iter().enumerate() {
            let v = row[i];
            if v.is_finite() {
                best = best.max(v / p as f64);
            }
        }
        if p < n {
            power = tropical_matmul(&power, m);
        }
    }
    best
}

/// The **minimum cycle mean** of `M` over finite directed cycles.
/// Returns +∞ when there is no finite directed cycle.
pub fn tropical_min_cycle_mean(m: &TropicalMatrix) -> f64 {
    m.validate();
    let n = m.n;
    if n == 0 {
        return f64::INFINITY;
    }
    // Min-plus: absent edges are +inf, not -inf. (Leaving -inf in
    // made every closed walk through a missing edge weigh -inf.)
    let mut power = m.clone();
    for row in &mut power.data {
        for v in row.iter_mut() {
            if *v == f64::NEG_INFINITY {
                *v = f64::INFINITY;
            }
        }
    }
    let min_m = power.clone();
    let mut best = f64::INFINITY;
    for p in 1..=n {
        for (i, row) in power.data.iter().enumerate() {
            let v = row[i];
            if v.is_finite() {
                best = best.min(v / p as f64);
            }
        }
        if p < n {
            let mut next = TropicalMatrix {
                n,
                data: vec![vec![f64::INFINITY; n]; n],
            };
            for i in 0..n {
                for j in 0..n {
                    for k in 0..n {
                        let s = power.data[i][k] + min_m.data[k][j];
                        if s < next.data[i][j] {
                            next.data[i][j] = s;
                        }
                    }
                }
            }
            power = next;
        }
    }
    best
}

/// Spread of cycle means: `λ_max − λ_min`. Zero iff every finite cycle
/// has the same mean (e.g. the identity).
///
/// This replaces a former `conservation_tropical` that returned the
/// *ratio* λ_max/λ_min — meaningless when the means are negative or
/// zero, and computed via negation, which turned absent edges (−∞)
/// into +∞ cycles. The ratio is retracted, not renamed.
pub fn cycle_mean_spread(m: &TropicalMatrix) -> f64 {
    tropical_eigenvalue(m) - tropical_min_cycle_mean(m)
}

/// The **tropical spectral radius** is the tropical eigenvalue.
pub fn tropical_spectral_radius(m: &TropicalMatrix) -> f64 {
    tropical_eigenvalue(m)
}

/// A **tropical eigenvector**: `v` with `M ⊗ v = λ ⊗ v` for
/// `λ = tropical_eigenvalue(m)`, or `None` when λ = −∞ (no finite cycle).
///
/// Construction: normalize `A = M − λ` (subtract λ from every finite
/// entry, so A's maximum cycle mean is 0), take the Kleene star `A*`,
/// and return the column of `A*` indexed by a critical node (a node on
/// a maximum-mean cycle, `A*[c][c] = 0`). Entries may be −∞ for nodes
/// that cannot reach the critical cycle; for irreducible `M` every
/// entry is finite. The returned vector satisfies the eigenvector
/// equation exactly (up to float rounding) — the tests pin this.
pub fn tropical_eigenvector(m: &TropicalMatrix) -> Option<Vec<f64>> {
    let lambda = tropical_eigenvalue(m);
    if !lambda.is_finite() {
        return None;
    }
    let n = m.n;
    let mut a = m.clone();
    for row in &mut a.data {
        for v in row.iter_mut() {
            if v.is_finite() {
                *v -= lambda;
            }
        }
    }
    let star = kleene_star(&a);
    // Critical nodes lie on a zero-mean cycle of A: diag of
    // A ⊕ A² ⊕ … ⊕ A^n is 0 there. (Diag of the full star is 0 for
    // every node via the identity term — that criterion chose
    // non-critical nodes in reducible matrices.)
    let mut strict = a.clone();
    let mut power = a.clone();
    for _ in 1..n {
        power = tropical_matmul(&power, &a);
        strict = strict.hadamard_max(&power);
    }
    let mut chosen: Option<usize> = None;
    for c in 0..n {
        if strict.data[c][c].abs() < 1e-9 {
            if (0..n).all(|i| star.data[i][c].is_finite()) {
                chosen = Some(c);
                break;
            }
            chosen.get_or_insert(c);
        }
    }
    let c = chosen?;
    Some((0..n).map(|i| star.data[i][c]).collect())
}

/// A tropical polynomial `p(x) = max_k (coeffs[k] + k·x)`.
///
/// `coeffs[k]` is the coefficient of `x^k`; −∞ means the term is absent.
/// At least one coefficient must be finite.
#[derive(Clone, Debug, PartialEq)]
pub struct TropicalPoly {
    pub coeffs: Vec<f64>,
}

impl TropicalPoly {
    /// # Panics
    /// If no coefficient is finite, or any is NaN/+∞.
    pub fn new(coeffs: Vec<f64>) -> Self {
        for &c in &coeffs {
            check_entry(c);
        }
        assert!(
            coeffs.iter().any(|c| c.is_finite()),
            "TropicalPoly needs at least one finite coefficient"
        );
        TropicalPoly { coeffs }
    }

    /// Degree: highest index with a finite coefficient.
    pub fn degree(&self) -> usize {
        self.coeffs
            .iter()
            .rposition(|c| c.is_finite())
            .expect("validated: at least one finite coefficient")
    }

    /// Evaluate: `p(x) = max_k (coeffs[k] + k·x)`. Finite for finite `x`.
    pub fn evaluate(&self, x: f64) -> f64 {
        self.coeffs
            .iter()
            .enumerate()
            .map(|(k, c)| c + k as f64 * x)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// **Tropical roots** — corners of the upper convex hull of
    /// `(k, coeffs[k])`, with multiplicity: a corner where the slope
    /// jumps by `s` contributes its root `s` times. Sorted ascending.
    /// A monomial (one finite coefficient) has no roots.
    pub fn roots(&self) -> Vec<f64> {
        let pts: Vec<(usize, f64)> = self
            .coeffs
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_finite())
            .map(|(k, &c)| (k, c))
            .collect();
        if pts.len() < 2 {
            return vec![];
        }
        // Upper convex hull. Collinear points are KEPT (cross == 0 does
        // not pop) and each hull edge expands to dx roots: popping
        // collinear points silently dropped root multiplicities.
        let mut hull: Vec<(usize, f64)> = Vec::new();
        for &p in &pts {
            while hull.len() >= 2 {
                let a = hull[hull.len() - 2];
                let b = hull[hull.len() - 1];
                let cross = (b.0 as f64 - a.0 as f64) * (p.1 - a.1)
                    - (b.1 - a.1) * (p.0 as f64 - a.0 as f64);
                if cross > 0.0 {
                    hull.pop();
                } else {
                    break;
                }
            }
            hull.push(p);
        }
        let mut roots = Vec::new();
        for w in hull.windows(2) {
            let dx = w[1].0 - w[0].0;
            let dy = w[1].1 - w[0].1;
            for _ in 0..dx {
                roots.push(-dy / dx as f64);
            }
        }
        roots
    }
}

impl fmt::Display for TropicalPoly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let terms: Vec<String> = self
            .coeffs
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_finite())
            .map(|(k, c)| match k {
                0 => format!("{c}"),
                1 => format!("{c}⊗x"),
                _ => format!("{c}⊗x^{k}"),
            })
            .collect();
        write!(f, "{}", terms.join(" ⊕ "))
    }
}

/// A tropical rational map `f(x) = p(x) − q(x)`: a difference of two
/// convex piecewise-linear functions.
#[derive(Clone, Debug, PartialEq)]
pub struct TropicalRational {
    pub numerator: TropicalPoly,
    pub denominator: TropicalPoly,
}

impl TropicalRational {
    pub fn new(num: TropicalPoly, den: TropicalPoly) -> Self {
        TropicalRational {
            numerator: num,
            denominator: den,
        }
    }

    /// Evaluate: `f(x) = p(x) − q(x)`. Finite for finite `x`.
    pub fn evaluate(&self, x: f64) -> f64 {
        self.numerator.evaluate(x) - self.denominator.evaluate(x)
    }

    /// Represent a **scalar ReLU chain** `x ↦ max(0, x+w₁) ↦ max(0, ·+w₂) …`
    /// as a tropical rational map. Each layer is a `1×1` matrix `[w]`;
    /// an empty chain is the identity `f(x) = x`.
    ///
    /// Key identity: if `f(x) = p(x) − q(x)` then
    /// `max(0, w + f(x)) = max(q(x), p(x) + w) − q(x)`, and the max of
    /// two tropical polynomials is a tropical polynomial (coefficientwise
    /// max), so the representation is closed under the chain step.
    ///
    /// Exact for scalar chains only; not a general ReLU network.
    ///
    /// # Panics
    /// If any layer is not `1×1` with a finite weight. (An earlier
    /// version silently read `data[0][0]` of any matrix, discarding the
    /// rest, and mapped the empty chain to the constant 0.)
    pub fn from_relu(layers: &[TropicalMatrix]) -> Self {
        let mut num = vec![f64::NEG_INFINITY, 0.0];
        let den = vec![0.0];
        for layer in layers {
            assert_eq!(
                layer.n, 1,
                "from_relu: scalar chain only, layer must be 1x1, got {}x{}",
                layer.n, layer.n
            );
            let w = layer.data[0][0];
            assert!(w.is_finite(), "from_relu: layer weight must be finite");
            let shifted: Vec<f64> = num.iter().map(|c| c + w).collect();
            let max_deg = den.len().max(shifted.len());
            let mut new_num = vec![f64::NEG_INFINITY; max_deg];
            for (i, c) in den.iter().enumerate() {
                new_num[i] = new_num[i].max(*c);
            }
            for (i, c) in shifted.iter().enumerate() {
                new_num[i] = new_num[i].max(*c);
            }
            num = new_num;
        }
        TropicalRational::new(TropicalPoly::new(num), TropicalPoly::new(den))
    }
}
