# tropical-algebra

**The max-plus semiring with spectral analysis, tropical polynomial roots, and the equivalence between tropical rational maps and ReLU neural networks.**

Pure Rust, zero dependencies. In the tropical semiring (ℝ ∪ {−∞}, ⊕, ⊗), addition is max and multiplication is ordinary addition. This seemingly simple swap produces deep connections to optimization, neural networks, and algebraic geometry.

## What This Gives You

- **Tropical scalar arithmetic** — `a ⊕ b = max(a,b)`, `a ⊗ b = a+b`, with proper identities
- **Tropical matrices** — max-plus linear algebra: multiplication, powers, Kleene star
- **Tropical polynomials** — roots, Newton polygons, and piecewise-linear structure
- **Neural network connection** — tropical rational maps are exactly ReLU networks
- **Zero dependencies** — all computation from scratch

## The Core Idea

In the tropical semiring:
- **Tropical addition:** `a ⊕ b = max(a, b)` (additive identity is −∞)
- **Tropical multiplication:** `a ⊗ b = a + b` (multiplicative identity is 0)

This makes every tropical polynomial a piecewise-linear convex function. The "roots" are the corners where the active term switches. A tropical rational function (ratio of two tropical polynomials) is a piecewise-linear function with both convex and concave regions — and this is *exactly* the function computed by a ReLU neural network.

## Quick Start

```rust
use tropical_algebra::{Tropical, tropical_add, tropical_multiply, TropicalMatrix};

// Tropical arithmetic
let a = Tropical::new(3.0);
let b = Tropical::new(5.0);
assert_eq!(tropical_add(a, b), Tropical::new(5.0)); // max(3, 5)
assert_eq!(tropical_multiply(a, b), Tropical::new(8.0)); // 3 + 5

// Identities
assert_eq!(Tropical::ZERO, Tropical::new(f64::NEG_INFINITY)); // additive identity
assert_eq!(Tropical::ONE, Tropical::new(0.0)); // multiplicative identity

// Tropical matrix
let mut m = TropicalMatrix::identity(3);
let result = m.multiply(&m); // tropical matrix power
```

## API Reference

| Type / Function | Description |
|----------------|-------------|
| `Tropical(f64)` | Wrapped scalar in the max-plus semiring |
| `Tropical::ZERO` | Additive identity (−∞) |
| `Tropical::ONE` | Multiplicative identity (0) |
| `tropical_add(a, b)` | max(a, b) |
| `tropical_multiply(a, b)` | a + b |
| `TropicalMatrix` | n×n matrix over the tropical semiring |
| `TropicalMatrix::identity(n)` | Diagonal of 0s, −∞ elsewhere |
| `TropicalMatrix::zeros(n)` | All −∞ |

## How It Fits

Part of the SuperInstance mathematical ecosystem:

- **[spectral-graph-core](https://github.com/SuperInstance/spectral-graph-core)** — Classical spectral graph theory
- **tropical-algebra** — Max-plus alternative to classical linear algebra (this repo)
- **[penrose-lattice](https://github.com/SuperInstance/penrose-lattice)** — Golden-ratio geometry and aperiodic tilings

## Testing

```bash
cargo test
```

## Installation

```toml
[dependencies]
tropical-algebra = { git = "https://github.com/SuperInstance/tropical-algebra" }
```

## License

MIT

Part of the [SuperInstance](https://github.com/SuperInstance) ecosystem.
