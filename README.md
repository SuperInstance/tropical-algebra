# tropical-semiring

**The max-plus semiring, finished properly:** scalars, matrices, the
tropical eigenvalue as maximum cycle mean, tropical polynomials with
roots counted with multiplicity, and scalar ReLU chains as tropical
rational maps. Pure Rust, zero dependencies.

> The repository is `SuperInstance/tropical-algebra`; the crate is
> published as **`tropical-semiring`** because the name
> `tropical-algebra` on crates.io belongs to another author. Import it
> as `tropical_semiring`.

## Install

```toml
[dependencies]
tropical-semiring = "0.1.0"
```

## Quick start

```rust
use tropical_semiring::*;

let a = Tropical::new(3.0);
let b = Tropical::new(5.0);
assert_eq!(a + b, Tropical::new(5.0)); // max(3, 5)
assert_eq!(a * b, Tropical::new(8.0)); // 3 + 5
assert_eq!(Tropical::ZERO, Tropical::new(f64::NEG_INFINITY));
assert_eq!(Tropical::ONE, Tropical::new(0.0));

// A weighted directed graph as a matrix: data[i][j] = weight of i -> j,
// -inf = no edge. The eigenvalue is the maximum cycle mean.
let m = TropicalMatrix::from_slice(3, &[
    f64::NEG_INFINITY, 2.0, f64::NEG_INFINITY,
    f64::NEG_INFINITY, f64::NEG_INFINITY, 3.0,
    1.0, f64::NEG_INFINITY, f64::NEG_INFINITY,
]);
assert!((tropical_eigenvalue(&m) - 2.0).abs() < 1e-9); // cycle 0->1->2->0, (2+3+1)/3
let v = tropical_eigenvector(&m).unwrap();
assert_eq!(m.mul_vec(&v), v.iter().map(|x| x + 2.0).collect::<Vec<_>>());

// Tropical polynomial p(x) = max(2, 3+x, 2x): convex piecewise-linear,
// roots are its corners.
let p = TropicalPoly::new(vec![2.0, 3.0, 0.0]);
assert_eq!(p.roots(), vec![-1.0, 3.0]);
```

## The theory, exactly

In the tropical semiring (ℝ ∪ {−∞}, ⊕, ⊗): `a ⊕ b = max(a, b)` with
identity −∞, and `a ⊗ b = a + b` with identity 0. Addition is
idempotent (`a ⊕ a = a`); there are no additive inverses. This is the
algebra of **longest paths and timing constraints**: if `M[i][j]` is
the delay from event `i` to event `j`, then `(M ⊗ v)[i]` is the latest
time event `i` can be forced to, and `M^p` is the best `p`-edge path.

**Eigenvalue = maximum cycle mean.** For a matrix `M`,
`λ = max over directed cycles of (cycle weight)/(cycle length)`,
computed exactly as `max_{1≤p≤n} max_i (M^p)[i][i]/p`. λ is the
asymptotic per-step growth rate of `M^p ⊗ v` — the throughput limit of
the timed system. If there is no finite directed cycle, λ = −∞ (not 0;
0 is the eigenvalue of the identity). The eigenvector is built from
the Kleene star of `M − λ` at a critical node and satisfies
`M ⊗ v = λ ⊗ v` exactly; entries are −∞ only for nodes that cannot
reach a critical cycle.

**Polynomials and roots.** `p(x) = max_k (c_k + k·x)` is convex
piecewise-linear with integer slopes. Its roots are the corners of the
upper convex hull of `(k, c_k)`, counted with multiplicity equal to the
slope jump: `max(0, x, 2x)` has root `0` with multiplicity 2.

**Rational maps and ReLU — the precise claim.** `f(x) = p(x) − q(x)` is
a difference of convex piecewise-linear functions.
`TropicalRational::from_relu` represents exactly a **scalar chain**
`x ↦ max(0, x+w₁) ↦ max(0, ·+w₂) ↦ …`, via
`max(0, w + p(x) − q(x)) = max(q(x), p(x)+w) − q(x)`. It does **not**
represent a general multivariate ReLU network; the sketch this crate
was finished from claimed that equivalence without the multivariate
machinery, and the claim is cut to what the code proves.

## API

| Item | Meaning |
|---|---|
| `Tropical`, `tropical_add`, `tropical_multiply` | semiring scalar, ⊕, ⊗ |
| `TropicalMatrix::zeros/identity/from_slice` | constructors (validated) |
| `tropical_matmul`, `tropical_pow`, `mul_vec`, `hadamard_max` | matrix ⊕/⊗ |
| `kleene_star` | `I ⊕ M ⊕ … ⊕ M^(n−1)` |
| `tropical_eigenvalue` / `tropical_spectral_radius` | max cycle mean (−∞ if acyclic) |
| `tropical_min_cycle_mean`, `cycle_mean_spread` | min cycle mean; λ_max − λ_min |
| `tropical_eigenvector` | `Option<Vec<f64>>`, `M ⊗ v = λ ⊗ v` |
| `TropicalPoly::{evaluate, roots, degree}` | convex PL function, corners w/ multiplicity |
| `TropicalRational::{evaluate, from_relu}` | `p − q`; scalar ReLU chain |

## When NOT to use this

- **Shortest paths**: that is the min-plus semiring. Negating a matrix
  does not convert this crate: −(−∞) = +∞ turns absent edges into
  infinite cycles. (A former `conservation_tropical` did exactly that
  and returned a λ_max/λ_min ratio that is meaningless for negative
  means; it is retracted, replaced by `cycle_mean_spread`.)
- **General ReLU networks / multivariate tropical geometry**: out of
  scope, see the precise claim above.
- **Sparse or large graphs**: matrices are dense `Vec<Vec<f64>>`,
  matmul is O(n³). For cycle-mean on a large sparse graph use a
  Karp-style O(n·m) algorithm on an adjacency list instead.
- Close but not this: ordinary spectral graph theory (Laplacian
  eigenvalues) is a different question — `spectral-cayley` /
  `certified-spectral-gap` in this estate. Scheduling with these
  delays as jobs is `lau-scheduling-theory`.

## Refusals (panics, by design)

NaN/+∞ entries, dimension mismatches, a polynomial with no finite
coefficient, and non-1×1 `from_relu` layers all panic with a message
naming the violation, rather than silently truncating or reading
`data[0][0]`. Acyclic eigenvalue is −∞ and eigenvector is `None` —
honest values, not defaults.

## Bugs fixed finishing the sketch (2026-12-27)

README example called a nonexistent `m.multiply()`; acyclic matrices
reported eigenvalue 0.0; the "eigenvector" was row-maxima of the wrong
star and satisfied no equation; root multiplicities were dropped
(collinear hull points popped); `from_relu(&[])` was the constant 0
instead of the identity and non-scalar layers were silently truncated
to `[0][0]`; `conservation_tropical`/`tropical_fiedler` were retracted
(ratio of signed means via negation). Each fix has a regression test;
eigenvalue/min-cycle-mean are pinned against brute-force cycle
enumeration, the eigenvector against its defining equation.

## License

MIT. Part of the [SuperInstance](https://github.com/SuperInstance) estate.
