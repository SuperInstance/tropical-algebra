//! # tropical-algebra
//!
//! The max-plus semiring with spectral analysis, tropical polynomial roots,
//! and the equivalence between tropical rational maps and piecewise-linear
//! (ReLU) neural networks.
//!
//! In the **tropical semiring** (ℝ ∪ {−∞}, ⊕, ⊗):
//! - `a ⊕ b = max(a, b)`  (tropical addition)
//! - `a ⊗ b = a + b`      (tropical multiplication)
//!
//! The additive identity is −∞ and the multiplicative identity is 0.

use std::fmt;

// ──────────────────────────────────────────────────────────────
// Tropical scalar
// ──────────────────────────────────────────────────────────────

/// A wrapped `f64` in the max-plus semiring.
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
pub struct Tropical(pub f64);

impl Tropical {
    /// Additive identity: −∞.
    pub const ZERO: Tropical = Tropical(f64::NEG_INFINITY);
    /// Multiplicative identity: 0.
    pub const ONE: Tropical = Tropical(0.0);

    #[inline]
    pub fn new(v: f64) -> Self { Tropical(v) }

    #[inline]
    pub fn value(self) -> f64 { self.0 }
}

impl fmt::Display for Tropical {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 == f64::NEG_INFINITY { write!(f, "ε") } else { write!(f, "{}", self.0) }
    }
}

/// Tropical addition: `max(a, b)`.
#[inline]
pub fn tropical_add(a: Tropical, b: Tropical) -> Tropical { Tropical(a.0.max(b.0)) }

/// Tropical multiplication: `a + b`.
#[inline]
pub fn tropical_multiply(a: Tropical, b: Tropical) -> Tropical { Tropical(a.0 + b.0) }

impl std::ops::Add for Tropical {
    type Output = Tropical;
    #[inline] fn add(self, rhs: Self) -> Self::Output { tropical_add(self, rhs) }
}

impl std::ops::Mul for Tropical {
    type Output = Tropical;
    #[inline] fn mul(self, rhs: Self) -> Self::Output { tropical_multiply(self, rhs) }
}

// ──────────────────────────────────────────────────────────────
// Tropical matrix
// ──────────────────────────────────────────────────────────────

/// An `n × n` matrix over the tropical semiring.
#[derive(Clone, Debug)]
pub struct TropicalMatrix {
    pub n: usize,
    pub data: Vec<Vec<f64>>,
}

impl TropicalMatrix {
    /// `n × n` matrix filled with −∞.
    pub fn zeros(n: usize) -> Self {
        TropicalMatrix { n, data: vec![vec![f64::NEG_INFINITY; n]; n] }
    }

    /// `n × n` tropical identity (0 on diagonal, −∞ elsewhere).
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n { m.data[i][i] = 0.0; }
        m
    }

    /// From a flat row-major slice.
    pub fn from_slice(n: usize, data: &[f64]) -> Self {
        let mut mat = Self::zeros(n);
        for i in 0..n {
            for j in 0..n { mat.data[i][j] = data[i * n + j]; }
        }
        mat
    }

    /// Tropical matrix–vector product: `(max_j) M[i][j] + v[j]`.
    pub fn mul_vec(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![f64::NEG_INFINITY; self.n];
        for i in 0..self.n {
            for j in 0..self.n {
                let s = self.data[i][j] + v[j];
                if s > out[i] { out[i] = s; }
            }
        }
        out
    }

    /// Element-wise max (Hadamard) of two matrices.
    pub fn hadamard_max(&self, other: &Self) -> Self {
        let mut m = Self::zeros(self.n);
        for i in 0..self.n {
            for j in 0..self.n { m.data[i][j] = self.data[i][j].max(other.data[i][j]); }
        }
        m
    }
}

impl fmt::Display for TropicalMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in &self.data {
            for (j, v) in row.iter().enumerate() {
                if *v == f64::NEG_INFINITY { write!(f, "ε")?; } else { write!(f, "{v}")?; }
                if j + 1 < self.n { write!(f, "\t")?; }
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// Tropical matrix multiplication: `(A ⊗ B)[i][j] = max_k (A[i][k] + B[k][j])`.
///
/// In graph terms this is the shortest-path distance product.
pub fn tropical_matmul(a: &TropicalMatrix, b: &TropicalMatrix) -> TropicalMatrix {
    let n = a.n;
    let mut c = TropicalMatrix::zeros(n);
    for i in 0..n {
        for j in 0..n {
            let mut best = f64::NEG_INFINITY;
            for k in 0..n {
                let s = a.data[i][k] + b.data[k][j];
                if s > best { best = s; }
            }
            c.data[i][j] = best;
        }
    }
    c
}

/// Compute `M^p` by repeated tropical squaring.
pub fn tropical_pow(m: &TropicalMatrix, mut p: usize) -> TropicalMatrix {
    let n = m.n;
    let mut result = TropicalMatrix::identity(n);
    let mut base = m.clone();
    while p > 0 {
        if p & 1 == 1 { result = tropical_matmul(&result, &base); }
        base = tropical_matmul(&base, &base);
        p >>= 1;
    }
    result
}

// ──────────────────────────────────────────────────────────────
// Tropical eigenvalue — max cycle mean via diagonal enumeration
// ──────────────────────────────────────────────────────────────

/// Compute the **tropical eigenvalue** (max cycle mean) of `M`.
///
/// Uses the fact that `λ = max_{p≥1} max_i M^p[i][i] / p`, computed for
/// `p = 1..n` which is exact for `n × n` matrices.
///
/// Returns `λ` such that `M ⊗ v = λ ⊗ v` has a solution.
/// For the identity matrix the answer is 0.
pub fn tropical_eigenvalue(m: &TropicalMatrix) -> f64 {
    let n = m.n;
    if n == 0 { return f64::NEG_INFINITY; }

    let mut best = f64::NEG_INFINITY;
    let mut power = m.clone();

    for p in 1..=n {
        for i in 0..n {
            let v = power.data[i][i];
            if v.is_finite() {
                let mean = v / p as f64;
                if mean > best { best = mean; }
            }
        }
        if p < n { power = tropical_matmul(&power, m); }
    }

    if best == f64::NEG_INFINITY { 0.0 } else { best }
}

/// The **tropical spectral radius** is the tropical eigenvalue (max cycle mean).
pub fn tropical_spectral_radius(m: &TropicalMatrix) -> f64 { tropical_eigenvalue(m) }

/// Compute a **tropical eigenvector** corresponding to the critical graph.
///
/// Uses the Kleene star `M^* = I ⊕ M ⊕ … ⊕ M^(n-1)`;
/// row-maxima of the star give the eigenvector.
pub fn tropical_eigenvector(m: &TropicalMatrix) -> Vec<f64> {
    let n = m.n;
    if n == 0 { return vec![]; }

    let mut star = TropicalMatrix::identity(n);
    let mut power = m.clone();
    for _ in 1..n {
        star = star.hadamard_max(&power);
        power = tropical_matmul(&power, m);
    }
    star = star.hadamard_max(&power);

    let mut v: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| star.data[i][j]).fold(f64::NEG_INFINITY, f64::max))
        .collect();

    let min_v = v.iter().cloned().fold(f64::INFINITY, f64::min);
    if min_v.is_finite() { for x in &mut v { *x -= min_v; } }
    v
}

// ──────────────────────────────────────────────────────────────
// Tropical polynomial
// ──────────────────────────────────────────────────────────────

/// A tropical polynomial `p(x) = max_i (coeffs[i] + i·x)`.
///
/// `coeffs[k]` is the tropical coefficient of `x^k`; −∞ means absent.
#[derive(Clone, Debug)]
pub struct TropicalPoly {
    pub coeffs: Vec<f64>,
}

impl TropicalPoly {
    pub fn new(coeffs: Vec<f64>) -> Self { TropicalPoly { coeffs } }

    /// Degree (highest index with a finite coefficient).
    pub fn degree(&self) -> usize {
        self.coeffs.iter().rposition(|c| c.is_finite()).unwrap_or(0)
    }

    /// Evaluate: `p(x) = max_k (coeffs[k] + k·x)`.
    pub fn evaluate(&self, x: f64) -> f64 {
        self.coeffs.iter().enumerate()
            .map(|(k, c)| c + k as f64 * x)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// **Tropical roots** — corners of the Newton polygon (upper convex hull).
    ///
    /// Each root is `−(slope between consecutive upper-hull vertices)`.
    pub fn roots(&self) -> Vec<f64> {
        let pts: Vec<(usize, f64)> = self.coeffs.iter().enumerate()
            .filter(|(_, c)| c.is_finite())
            .map(|(k, &c)| (k, c))
            .collect();
        if pts.len() < 2 { return vec![]; }

        // Upper convex hull (Andrew's monotone chain).
        let mut hull: Vec<(usize, f64)> = Vec::new();
        for &p in &pts {
            while hull.len() >= 2 {
                let a = hull[hull.len() - 2];
                let b = hull[hull.len() - 1];
                let cross = (b.0 as f64 - a.0 as f64) * (p.1 - a.1)
                    - (b.1 - a.1) * (p.0 as f64 - a.0 as f64);
                if cross >= 0.0 { hull.pop(); } else { break; }
            }
            hull.push(p);
        }

        hull.windows(2)
            .map(|w| {
                let dx = w[1].0 as f64 - w[0].0 as f64;
                let dy = w[1].1 - w[0].1;
                -dy / dx
            })
            .collect()
    }
}

impl fmt::Display for TropicalPoly {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let terms: Vec<String> = self.coeffs.iter().enumerate()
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

// ──────────────────────────────────────────────────────────────
// Tropical rational maps
// ──────────────────────────────────────────────────────────────

/// A tropical rational map `f(x) = p(x) ⊘ q(x) = p(x) − q(x)` in max-plus.
///
/// Equivalent to a piecewise-linear function; connects directly to ReLU networks.
#[derive(Clone, Debug)]
pub struct TropicalRational {
    pub numerator: TropicalPoly,
    pub denominator: TropicalPoly,
}

impl TropicalRational {
    pub fn new(num: TropicalPoly, den: TropicalPoly) -> Self {
        TropicalRational { numerator: num, denominator: den }
    }

    /// Evaluate: `f(x) = p(x) − q(x)`.
    pub fn evaluate(&self, x: f64) -> f64 {
        self.numerator.evaluate(x) - self.denominator.evaluate(x)
    }

    /// Convert a stack of ReLU layers (weight matrices) into a tropical rational.
    ///
    /// For a single scalar layer with weight `w`: `y = max(0, w + x)`.
    /// For multiple layers, each composition alternates affine shift and
    /// `max(0, ·)`, expanding the piecewise-linear representation.
    ///
    /// **Key identity:** `max(0, w + f(x)) = max(q(x), p(x)+w) − q(x)`
    /// where `f(x) = p(x) − q(x)`.
    pub fn from_relu(layers: &[TropicalMatrix]) -> Self {
        if layers.is_empty() {
            return TropicalRational::new(
                TropicalPoly::new(vec![0.0]),
                TropicalPoly::new(vec![0.0]),
            );
        }

        // Start: f(x) = x  →  p(x) = x (coeffs [−∞, 0]), q(x) = 0 (coeffs [0]).
        let mut num = vec![f64::NEG_INFINITY, 0.0];
        let mut den = vec![0.0];

        for layer in layers {
            let w = layer.data[0][0]; // scalar weight

            // max(0, w + p(x) − q(x)) = max(q(x), p(x) + w) − q(x)
            let shifted_num: Vec<f64> = num.iter().map(|c| c + w).collect();
            let max_deg = den.len().max(shifted_num.len());
            let mut new_num = vec![f64::NEG_INFINITY; max_deg];
            for (i, c) in den.iter().enumerate() { new_num[i] = new_num[i].max(*c); }
            for (i, c) in shifted_num.iter().enumerate() { new_num[i] = new_num[i].max(*c); }
            num = new_num;
        }

        TropicalRational::new(TropicalPoly::new(num), TropicalPoly::new(den))
    }
}

// ──────────────────────────────────────────────────────────────
// Tropical conservation / Fiedler
// ──────────────────────────────────────────────────────────────

/// Tropical conservation ratio: `λ_max / λ_min`.
///
/// `λ_max` is the max cycle mean; `λ_min` is the min cycle mean (via negation).
pub fn conservation_tropical(m: &TropicalMatrix) -> f64 {
    let lam_max = tropical_eigenvalue(m);
    let neg = TropicalMatrix {
        n: m.n,
        data: m.data.iter().map(|r| r.iter().map(|v| -v).collect()).collect(),
    };
    let lam_min = -tropical_eigenvalue(&neg);
    if lam_min == 0.0 && lam_max == 0.0 { 1.0 } else { lam_max / lam_min }
}

/// Tropical Fiedler vector — analogue of algebraic-connectivity eigenvector.
///
/// Subtract `λ·I` from `M`, compute the Kleene star, and take row-maxima.
pub fn tropical_fiedler(m: &TropicalMatrix) -> Vec<f64> {
    let n = m.n;
    let lambda = tropical_eigenvalue(m);

    let mut m_lambda = m.clone();
    for i in 0..n { m_lambda.data[i][i] -= lambda; }

    let mut star = TropicalMatrix::identity(n);
    let mut power = m_lambda.clone();
    for _ in 1..n {
        star = star.hadamard_max(&power);
        power = tropical_matmul(&power, &m_lambda);
    }
    star = star.hadamard_max(&power);

    let mut fiedler: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| star.data[i][j]).fold(f64::NEG_INFINITY, f64::max))
        .collect();

    let min_v = fiedler.iter().cloned().fold(f64::INFINITY, f64::min);
    if min_v.is_finite() { for x in &mut fiedler { *x -= min_v; } }
    fiedler
}

// ──────────────────────────────────────────────────────────────
// Tests
// ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tropical_add() {
        assert_eq!(tropical_add(Tropical(3.0), Tropical(5.0)), Tropical(5.0));
    }

    #[test]
    fn test_tropical_mul() {
        assert_eq!(tropical_multiply(Tropical(3.0), Tropical(5.0)), Tropical(8.0));
    }

    #[test]
    fn test_tropical_eigenvalue_identity() {
        let id = TropicalMatrix::identity(3);
        let ev = tropical_eigenvalue(&id);
        assert!((ev).abs() < 1e-9, "eigenvalue of I should be 0, got {ev}");
    }

    #[test]
    fn test_tropical_matmul_shortest_path() {
        let mut m = TropicalMatrix::zeros(3);
        m.data[0][1] = 2.0;
        m.data[1][2] = 3.0;
        m.data[0][2] = 7.0;
        let m2 = tropical_matmul(&m, &m);
        // 0→2 via node 1: 2+3=5 (better than direct 7+(-∞))
        assert!((m2.data[0][2] - 5.0).abs() < 1e-9, "expected 5, got {}", m2.data[0][2]);
    }

    #[test]
    fn test_tropical_poly_evaluate() {
        // p(x) = max(2, 3+x, 2x)
        let p = TropicalPoly::new(vec![2.0, 3.0, 0.0]);
        assert!((p.evaluate(1.0) - 4.0).abs() < 1e-9);  // max(2, 4, 2) = 4
        assert!((p.evaluate(0.0) - 3.0).abs() < 1e-9);  // max(2, 3, 0) = 3
        assert!((p.evaluate(5.0) - 10.0).abs() < 1e-9); // max(2, 8, 10) = 10
    }

    #[test]
    fn test_tropical_poly_roots() {
        // p(x) = max(2, 3+x, 2x). Points: (0,2), (1,3), (2,0).
        // Upper hull: all three points. Roots = -1, 3.
        let p = TropicalPoly::new(vec![2.0, 3.0, 0.0]);
        let roots = p.roots();
        assert_eq!(roots.len(), 2, "should have 2 roots, got {roots:?}");
        assert!((roots[0] - (-1.0)).abs() < 1e-9, "root 0: {}", roots[0]);
        assert!((roots[1] - 3.0).abs() < 1e-9, "root 1: {}", roots[1]);
    }

    #[test]
    fn test_relu_single_layer() {
        // y = max(0, 2 + x)
        let w = TropicalMatrix::from_slice(1, &[2.0]);
        let tr = TropicalRational::from_relu(&[w]);
        assert!((tr.evaluate(-1.0) - 1.0).abs() < 1e-9, "at x=-1: got {}", tr.evaluate(-1.0));
        assert!((tr.evaluate(-5.0) - 0.0).abs() < 1e-9, "at x=-5: got {}", tr.evaluate(-5.0));
        assert!((tr.evaluate(3.0) - 5.0).abs() < 1e-9, "at x=3: got {}", tr.evaluate(3.0));
    }

    #[test]
    fn test_spectral_radius_cycle() {
        let mut m = TropicalMatrix::zeros(2);
        m.data[0][0] = 1.0;
        m.data[1][1] = 2.0;
        let sr = tropical_spectral_radius(&m);
        assert!((sr - 2.0).abs() < 1e-9, "spectral radius should be 2, got {sr}");
    }

    #[test]
    fn test_eigenvector_identity() {
        let id = TropicalMatrix::identity(3);
        let v = tropical_eigenvector(&id);
        for vi in &v {
            assert!(vi.abs() < 1e-9, "eigenvector of I should be ~0, got {vi}");
        }
    }

    #[test]
    fn test_conservation_identity() {
        let id = TropicalMatrix::identity(2);
        let c = conservation_tropical(&id);
        assert!((c - 1.0).abs() < 1e-9, "conservation of I should be 1, got {c}");
    }

    #[test]
    fn test_fiedler_finite() {
        let mut m = TropicalMatrix::zeros(3);
        m.data[0][1] = 1.0;
        m.data[1][2] = 2.0;
        m.data[2][0] = 3.0;
        let f = tropical_fiedler(&m);
        assert_eq!(f.len(), 3);
        for v in &f { assert!(v.is_finite(), "fiedler entry should be finite: {v}"); }
    }
}
