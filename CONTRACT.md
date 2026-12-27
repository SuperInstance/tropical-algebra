# CONTRACT — tropical-semiring

- **Does:** max-plus algebra. Scalars (`Tropical`), dense matrices,
  eigenvalue = maximum cycle mean with an exact eigenvector, min cycle
  mean and spread, tropical polynomials (convex piecewise-linear) with
  roots counted with multiplicity, tropical rational maps `p − q`
  including exact representation of scalar ReLU chains.
- **When NOT to use:** shortest paths (min-plus; negating turns absent
  edges into +∞ cycles — never negate into this crate); general
  multivariate ReLU networks or tropical geometry (only scalar chains
  are represented); large sparse graphs (dense O(n³) matmul — use a
  Karp cycle-mean on adjacency lists); ordinary Laplacian spectra
  (close but not this: `spectral-cayley`, `certified-spectral-gap`).
- **Inputs:** entries finite or −∞ (−∞ = absent edge/term). Matrices
  square; `from_slice` needs exactly `n*n` entries. Polynomials need
  ≥1 finite coefficient. `from_relu` layers must be 1×1 finite.
- **Refusals:** panics naming the violation on NaN/+∞ entries,
  dimension mismatch, empty polynomial, non-scalar ReLU layer. No
  silent truncation, no default values: acyclic eigenvalue is −∞,
  eigenvector is `None`, min cycle mean of an acyclic matrix is +∞.
- **Guarantees:** semiring laws; matmul associative with identity;
  eigenvalue/min-cycle-mean exact (pinned vs brute-force cycle
  enumeration in tests); eigenvector satisfies `M ⊗ v = λ ⊗ v`
  (entries −∞ only off the critical reachability); roots sorted with
  multiplicity = slope jump; `from_relu` equals direct chain
  composition, empty chain = identity.
- **Complexity:** matmul O(n³); eigenvalue O(n⁴) naive powers (exact,
  small-n instrument); roots O(d log d)-ish hull over degree d.
- **Goes with:** `lau-scheduling-theory` (delays as jobs),
  `spectral-cayley` (classical spectra, the near miss),
  `constraint-diffusion` (max-plus timing as constraint propagation).
- **Status:** 0.1.0, MIT, zero dependencies. Repo
  `SuperInstance/tropical-algebra`; crates.io name `tropical-semiring`
  (`tropical-algebra` belongs to another author).
