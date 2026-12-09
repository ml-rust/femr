//! Point-membership oracles that describe a solid domain to immersed (fictitious-domain) solvers
//! without a body-fitted mesh.

/// Answers whether a point lies inside a solid domain.
///
/// Immersed solvers such as the finite cell method call [`InsideOracle::contains`] at sample
/// points of a background grid to decide which cells carry material. The oracle owns the
/// geometry; the solver never sees it.
///
/// Coordinates are in meters, in the same frame as the solver's grid bounds. Points exactly on
/// the boundary may report either value: the oracle decides. Solvers sample points strictly
/// inside grid cells, but a grid face can still coincide with a geometric face.
///
/// For a ray-parity (crossing-count) oracle on geometry aligned with the grid axes, cast rays in
/// a skew direction (not parallel to any axis or face) so a ray does not graze an edge or face
/// and miscount.
///
/// Any `Fn([f64; 3]) -> bool + Sync` closure is an oracle.
pub trait InsideOracle: Sync {
    /// Returns `true` when the point `p` (`[x, y, z]` in m) lies inside the domain.
    fn contains(&self, p: [f64; 3]) -> bool;
}

impl<F> InsideOracle for F
where
    F: Fn([f64; 3]) -> bool + Sync + ?Sized,
{
    #[inline]
    fn contains(&self, p: [f64; 3]) -> bool {
        self(p)
    }
}

#[cfg(test)]
mod tests {
    use super::InsideOracle;

    fn probe(oracle: &impl InsideOracle, p: [f64; 3]) -> bool {
        oracle.contains(p)
    }

    #[test]
    fn closure_acts_as_oracle() {
        let unit_ball = |p: [f64; 3]| p[0] * p[0] + p[1] * p[1] + p[2] * p[2] < 1.0;
        assert!(probe(&unit_ball, [0.1, 0.2, 0.3]));
        assert!(!probe(&unit_ball, [1.0, 1.0, 0.0]));
    }
}
