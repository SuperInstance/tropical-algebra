use tropical_semiring::*;

fn main() {
    // Longest-path matrix: eigenvalue = maximum cycle mean.
    let m = TropicalMatrix::from_slice(
        3,
        &[
            f64::NEG_INFINITY,
            2.0,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            3.0,
            1.0,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
    );
    println!("eigenvalue (max cycle mean): {}", tropical_eigenvalue(&m)); // (2+3+1)/3 = 2
    println!("eigenvector: {:?}", tropical_eigenvector(&m));

    let p = TropicalPoly::new(vec![2.0, 3.0, 0.0]); // max(2, 3+x, 2x)
    println!("roots of max(2, 3+x, 2x): {:?}", p.roots()); // [-1, 3]
}
