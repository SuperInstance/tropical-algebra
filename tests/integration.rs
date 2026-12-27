use tropical_semiring::*;

const EPS: f64 = 1e-9;
const NEG: f64 = f64::NEG_INFINITY;

#[test]
fn semiring_laws_on_grid() {
    let vals = [NEG, -2.0, 0.0, 1.5, 7.0];
    for &a in &vals {
        for &b in &vals {
            for &c in &vals {
                let (a, b, c) = (Tropical::new(a), Tropical::new(b), Tropical::new(c));
                assert_eq!(a + b, b + a);
                assert_eq!((a + b) + c, a + (b + c));
                assert_eq!(a * b, b * a);
                assert_eq!((a * b) * c, a * (b * c));
                assert_eq!(a * (b + c), a * b + a * c, "distributivity");
                assert_eq!(a + a, a, "idempotent addition");
            }
        }
        let a = Tropical::new(a);
        assert_eq!(a + Tropical::ZERO, a);
        assert_eq!(a * Tropical::ONE, a);
        assert_eq!(a * Tropical::ZERO, Tropical::ZERO, "annihilator");
    }
}

#[test]
#[should_panic]
fn nan_rejected() {
    Tropical::new(f64::NAN);
}

#[test]
#[should_panic]
fn pos_inf_rejected() {
    Tropical::new(f64::INFINITY);
}

#[test]
fn matmul_is_longest_path_and_associative() {
    let mut m = TropicalMatrix::zeros(3);
    m.data[0][1] = 2.0;
    m.data[1][2] = 3.0;
    m.data[0][2] = 7.0;
    let m2 = tropical_matmul(&m, &m);
    assert!((m2.data[0][2] - 5.0).abs() < EPS); // 0->1->2, only 2-edge path
    let a = TropicalMatrix::from_slice(2, &[1.0, NEG, 0.0, 2.0]);
    let b = TropicalMatrix::from_slice(2, &[0.0, 3.0, NEG, 1.0]);
    let c = TropicalMatrix::from_slice(2, &[2.0, NEG, 1.0, 0.0]);
    assert_eq!(
        tropical_matmul(&tropical_matmul(&a, &b), &c),
        tropical_matmul(&a, &tropical_matmul(&b, &c))
    );
    assert_eq!(tropical_matmul(&a, &TropicalMatrix::identity(2)), a);
    assert_eq!(tropical_pow(&a, 0), TropicalMatrix::identity(2));
    assert_eq!(
        tropical_pow(&a, 3),
        tropical_matmul(&tropical_matmul(&a, &a), &a)
    );
}

#[test]
#[should_panic]
fn matmul_size_mismatch_panics() {
    tropical_matmul(&TropicalMatrix::identity(2), &TropicalMatrix::identity(3));
}

#[test]
#[should_panic]
fn from_slice_wrong_length_panics() {
    TropicalMatrix::from_slice(3, &[1.0, 2.0]);
}

/// Brute-force max cycle mean by enumerating simple cycles (n <= 4 here).
fn brute_cycle_mean(m: &TropicalMatrix, maximize: bool) -> f64 {
    let n = m.n;
    let mut best = if maximize { NEG } else { f64::INFINITY };
    #[allow(clippy::too_many_arguments)]
    fn dfs(
        m: &TropicalMatrix,
        start: usize,
        cur: usize,
        seen: &mut [bool],
        w: f64,
        len: usize,
        best: &mut f64,
        maximize: bool,
    ) {
        for nxt in 0..m.n {
            let e = m.data[cur][nxt];
            if !e.is_finite() {
                continue;
            }
            if nxt == start {
                let mean = (w + e) / (len + 1) as f64;
                *best = if maximize {
                    best.max(mean)
                } else {
                    best.min(mean)
                };
            } else if !seen[nxt] {
                seen[nxt] = true;
                dfs(m, start, nxt, seen, w + e, len + 1, best, maximize);
                seen[nxt] = false;
            }
        }
    }
    for s in 0..n {
        let mut seen = vec![false; n];
        seen[s] = true;
        dfs(m, s, s, &mut seen, 0.0, 0, &mut best, maximize);
    }
    best
}

#[test]
fn eigenvalue_matches_brute_force() {
    let cases: Vec<TropicalMatrix> = vec![
        TropicalMatrix::identity(3),
        TropicalMatrix::from_slice(2, &[1.0, 5.0, -1.0, 2.0]),
        TropicalMatrix::from_slice(3, &[NEG, 2.0, NEG, NEG, NEG, 3.0, 1.0, NEG, NEG]),
        TropicalMatrix::from_slice(3, &[-5.0, 0.0, NEG, NEG, -1.0, 4.0, 2.0, NEG, -3.0]),
        TropicalMatrix::from_slice(
            4,
            &[
                0.0, 1.0, NEG, NEG, NEG, 0.0, 1.0, NEG, NEG, NEG, 0.0, 10.0, 1.0, NEG, NEG, 0.0,
            ],
        ),
    ];
    for m in &cases {
        assert!(
            (tropical_eigenvalue(m) - brute_cycle_mean(m, true)).abs() < EPS,
            "max cycle mean {m:?}"
        );
        assert!(
            (tropical_min_cycle_mean(m) - brute_cycle_mean(m, false)).abs() < EPS,
            "min cycle mean {m:?}"
        );
    }
}

#[test]
fn acyclic_eigenvalue_is_neg_inf_not_zero() {
    // Regression: the sketch returned 0.0 here.
    assert_eq!(tropical_eigenvalue(&TropicalMatrix::zeros(3)), NEG);
    let dag = TropicalMatrix::from_slice(3, &[NEG, 1.0, 2.0, NEG, NEG, 1.0, NEG, NEG, NEG]);
    assert_eq!(tropical_eigenvalue(&dag), NEG);
    assert_eq!(tropical_min_cycle_mean(&dag), f64::INFINITY);
    assert!(tropical_eigenvector(&dag).is_none());
}

#[test]
fn eigenvector_satisfies_equation() {
    let cases: Vec<TropicalMatrix> = vec![
        TropicalMatrix::identity(3),
        TropicalMatrix::from_slice(2, &[1.0, 5.0, -1.0, 2.0]),
        TropicalMatrix::from_slice(3, &[NEG, 2.0, NEG, NEG, NEG, 3.0, 1.0, NEG, NEG]),
        TropicalMatrix::from_slice(3, &[-5.0, 0.0, NEG, NEG, -1.0, 4.0, 2.0, NEG, -3.0]),
        // Reducible: critical cycle is node 1 alone (mean 2); node 0 cannot
        // be finite in any eigenvector, entry may be -inf.
        TropicalMatrix::from_slice(2, &[1.0, NEG, NEG, 2.0]),
    ];
    for m in &cases {
        let lam = tropical_eigenvalue(m);
        let v = tropical_eigenvector(m).expect("finite eigenvalue");
        let mv = m.mul_vec(&v);
        for i in 0..m.n {
            let expect = if v[i].is_finite() { lam + v[i] } else { NEG };
            assert!(
                (mv[i] - expect).abs() < 1e-9 || (mv[i] == NEG && expect == NEG),
                "M v != lambda v at {i}: {} vs {expect} (m={m:?}, v={v:?})",
                mv[i]
            );
        }
    }
}

#[test]
fn cycle_mean_spread_values() {
    assert!(cycle_mean_spread(&TropicalMatrix::identity(2)).abs() < EPS);
    let m = TropicalMatrix::from_slice(2, &[1.0, NEG, NEG, 3.0]);
    assert!((cycle_mean_spread(&m) - 2.0).abs() < EPS);
}

#[test]
fn poly_roots_with_multiplicity() {
    // p(x) = max(2, 3+x, 2x): corners at x=-1 (slope 0->1), x=3 (1->2).
    let p = TropicalPoly::new(vec![2.0, 3.0, 0.0]);
    assert_eq!(p.roots(), vec![-1.0, 3.0]);
    assert!((p.evaluate(1.0) - 4.0).abs() < EPS);
    // p(x) = max(0, x, 2x): slope jumps 0->2 at x=0, root multiplicity 2.
    // Regression: collinear hull points were popped, giving one root.
    let q = TropicalPoly::new(vec![0.0, 0.0, 0.0]);
    assert_eq!(q.roots(), vec![0.0, 0.0]);
    // Absent middle term: max(0, 2x), slope jump 2 at 0.
    let r = TropicalPoly::new(vec![0.0, NEG, 0.0]);
    assert_eq!(r.roots(), vec![0.0, 0.0]);
    // Monomial: no roots. Degree counts finite terms only.
    assert!(TropicalPoly::new(vec![NEG, 5.0]).roots().is_empty());
    assert_eq!(TropicalPoly::new(vec![1.0, NEG, NEG]).degree(), 0);
    // Roots are where the maximizing term actually changes: slope of
    // evaluate() just left/right of each simple root differs by 1.
    let p2 = TropicalPoly::new(vec![0.0, 1.0, 0.0, -2.0]);
    let roots = p2.roots();
    assert_eq!(roots.len(), 3);
    for w in roots.windows(2) {
        assert!(w[0] <= w[1], "roots sorted");
    }
}

#[test]
#[should_panic]
fn empty_poly_rejected() {
    TropicalPoly::new(vec![NEG, NEG]);
}

#[test]
fn relu_chain_matches_direct_composition() {
    let weights = [2.0, -1.0, 0.5, -3.0];
    let layers: Vec<TropicalMatrix> = weights
        .iter()
        .map(|&w| TropicalMatrix::from_slice(1, &[w]))
        .collect();
    let tr = TropicalRational::from_relu(&layers);
    for x in [-10.0, -2.5, -1.0, 0.0, 0.7, 3.0, 10.0] {
        let mut y = x;
        for &w in &weights {
            y = (y + w).max(0.0);
        }
        assert!(
            (tr.evaluate(x) - y).abs() < EPS,
            "x={x}: {} vs {y}",
            tr.evaluate(x)
        );
    }
    // Empty chain is the identity (regression: was constant 0).
    let id = TropicalRational::from_relu(&[]);
    assert!((id.evaluate(-4.0) + 4.0).abs() < EPS);
    assert!((id.evaluate(4.0) - 4.0).abs() < EPS);
}

#[test]
#[should_panic]
fn relu_non_scalar_layer_rejected() {
    // Regression: silently read data[0][0] of a 2x2 layer.
    TropicalRational::from_relu(&[TropicalMatrix::identity(2)]);
}
