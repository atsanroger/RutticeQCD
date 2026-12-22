//! Spinors, gamma matrices, and the two halves of a hopping term: transport and sink.
//!
//! The Dirac-representation matrices use the same convention as Bridge++ so that results
//! can be compared; only the matrix entries are taken from there.

use super::{ColorMatrix, Cplx, NColor, NColorReals, NComplex, Number};

/// Number of Dirac spin components, `NSpin` as in cuda_bridge (`base/constant.h`).
#[allow(non_upper_case_globals)]
pub const NSpin: usize = 4;
/// Spin components of a projected half color-spinor, `NSpinHalf` as in cuda_bridge (`base/constant.h`).
#[allow(non_upper_case_globals)]
pub const NSpinHalf: usize = 2;
/// Real elements per color-spinor (`NComplex * NColor * NSpin`), `NColorSpinorReals` as in cuda_bridge.
#[allow(non_upper_case_globals)]
pub const NColorSpinorReals: usize = NComplex * NColor * NSpin;
/// Real elements per projected half color-spinor (`NSpinHalf * NColorReals`), `NHalfColorSpinorReals` as in cuda_bridge.
#[allow(non_upper_case_globals)]
pub const NHalfColorSpinorReals: usize = NSpinHalf * NColorReals;
/// Real elements of the two 6x6 Hermitian clover blocks, `NCloverReals` as in cuda_bridge.
#[allow(non_upper_case_globals)]
pub const NCloverReals: usize = 2 * (NColor * NSpinHalf) * (NColor * NSpinHalf);

pub(crate) type ColorVector<T> = [Cplx<T>; NColor];

/// Spin outermost, color inside: component (spin, c) is at real index `2 * (c + NColor * spin)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spinor<T>(pub [ColorVector<T>; NSpin]);

/// The two independent spin components of a projected spinor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HalfSpinor<T>(pub [ColorVector<T>; 2]);

impl<T: Number> Spinor<T> {
    #[inline(always)]
    pub fn zero() -> Self {
        Self([[Cplx::ZERO; NColor]; NSpin])
    }

    #[inline(always)]
    pub fn from_reals(v: &[T]) -> Self {
        let mut p = Self::zero();
        for spin in 0..NSpin {
            for c in 0..NColor {
                let k = 2 * (c + NColor * spin);
                p.0[spin][c] = Cplx::new(v[k], v[k + 1]);
            }
        }
        p
    }

    #[inline(always)]
    pub fn write_reals(&self, v: &mut [T]) {
        for spin in 0..NSpin {
            for c in 0..NColor {
                let k = 2 * (c + NColor * spin);
                v[k] = self.0[spin][c].re;
                v[k + 1] = self.0[spin][c].im;
            }
        }
    }

    #[inline(always)]
    pub fn add(&self, o: &Self) -> Self {
        let mut p = *self;
        for spin in 0..NSpin {
            for c in 0..NColor {
                p.0[spin][c] += o.0[spin][c];
            }
        }
        p
    }

    /// `self - k * o`.
    #[inline(always)]
    pub fn sub_scaled(&self, k: T, o: &Self) -> Self {
        let mut p = *self;
        for spin in 0..NSpin {
            for c in 0..NColor {
                p.0[spin][c] = p.0[spin][c] - o.0[spin][c].scale(k);
            }
        }
        p
    }

    /// Multiply every spin component by a color matrix.
    #[inline(always)]
    pub fn color_mul(&self, m: &ColorMatrix<T>) -> Self {
        Self(core::array::from_fn(|spin| m.mul_vec(&self.0[spin])))
    }
}

impl<T: Number> HalfSpinor<T> {
    #[inline(always)]
    pub(crate) fn scale_cplx(&self, z: Cplx<T>) -> Self {
        Self([scale_color(z, &self.0[0]), scale_color(z, &self.0[1])])
    }
}

/// Reals in a packed Hermitian 6 × 6 matrix: the six real diagonal entries, then the
/// upper triangle row by row as (re, im) pairs.
pub(crate) const HERMITIAN6_REALS: usize = NCloverReals / 2;

/// `M v` for a packed Hermitian 6 × 6 matrix.
#[inline(always)]
pub(crate) fn hermitian6_mul<T: Number>(
    m: &[T; HERMITIAN6_REALS],
    v: &[Cplx<T>; 6],
) -> [Cplx<T>; 6] {
    let mut out: [Cplx<T>; 6] = core::array::from_fn(|r| v[r].scale(m[r]));
    let mut k = 6;
    for r in 0..6 {
        for c in r + 1..6 {
            let z = Cplx::new(m[k], m[k + 1]);
            out[r] += z * v[c];
            out[c] += z.conj() * v[r];
            k += 2;
        }
    }
    out
}

/// A fourth root of unity. Multiplying by one needs no floating-point multiplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    One,
    I,
    MinusOne,
    MinusI,
}

impl Unit {
    const fn power(self) -> u8 {
        match self {
            Unit::One => 0,
            Unit::I => 1,
            Unit::MinusOne => 2,
            Unit::MinusI => 3,
        }
    }
    const fn from_power(k: u8) -> Self {
        match k % 4 {
            0 => Unit::One,
            1 => Unit::I,
            2 => Unit::MinusOne,
            _ => Unit::MinusI,
        }
    }
    pub const fn mul(self, o: Self) -> Self {
        Self::from_power(self.power() + o.power())
    }
    pub const fn neg(self) -> Self {
        Self::from_power(self.power() + 2)
    }
    pub const fn conj(self) -> Self {
        Self::from_power(4 - self.power())
    }

    #[inline(always)]
    pub fn times<T: Number>(self, z: Cplx<T>) -> Cplx<T> {
        match self {
            Unit::One => z,
            Unit::I => Cplx::new(-z.im, z.re),
            Unit::MinusOne => -z,
            Unit::MinusI => Cplx::new(z.im, -z.re),
        }
    }
}

/// A gamma matrix with exactly one non-zero entry per row: `(γ ψ)_a = val[a] * ψ_{col[a]}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gamma {
    pub col: [usize; NSpin],
    pub val: [Unit; NSpin],
}

impl Gamma {
    pub(crate) const IDENTITY: Gamma = Gamma {
        col: [0, 1, 2, 3],
        val: [Unit::One; NSpin],
    };

    /// The matrix multiplied by a fourth root of unity.
    pub fn scaled(&self, u: Unit) -> Gamma {
        Gamma {
            col: self.col,
            val: core::array::from_fn(|r| self.val[r].mul(u)),
        }
    }

    /// The matrix product `self * o`.
    pub fn mul(&self, o: &Gamma) -> Gamma {
        // (a b psi)_r = a.val[r] * b.val[a.col[r]] * psi_{b.col[a.col[r]]}
        Gamma {
            col: core::array::from_fn(|r| o.col[self.col[r]]),
            val: core::array::from_fn(|r| self.val[r].mul(o.val[self.col[r]])),
        }
    }

    #[inline(always)]
    pub fn apply<T: Number>(&self, psi: &Spinor<T>) -> Spinor<T> {
        Spinor(core::array::from_fn(|a| {
            core::array::from_fn(|c| self.val[a].times(psi.0[self.col[a]][c]))
        }))
    }
}

/// A choice of gamma matrices. `GAMMA[mu]` for the four directions (x, y, z, t).
pub trait GammaRepre: Copy + Send + Sync + 'static {
    const GAMMA: [Gamma; 4];
    const GAMMA5: Gamma;
}

/// Dirac representation: γ4 diagonal.
#[derive(Clone, Copy, Debug)]
pub struct Dirac;

impl GammaRepre for Dirac {
    const GAMMA: [Gamma; 4] = [
        Gamma {
            col: [3, 2, 1, 0],
            val: [Unit::MinusI, Unit::MinusI, Unit::I, Unit::I],
        },
        Gamma {
            col: [3, 2, 1, 0],
            val: [Unit::MinusOne, Unit::One, Unit::One, Unit::MinusOne],
        },
        Gamma {
            col: [2, 3, 0, 1],
            val: [Unit::MinusI, Unit::I, Unit::I, Unit::MinusI],
        },
        Gamma {
            col: [0, 1, 2, 3],
            val: [Unit::One, Unit::One, Unit::MinusOne, Unit::MinusOne],
        },
    ];
    const GAMMA5: Gamma = Gamma {
        col: [2, 3, 0, 1],
        val: [Unit::One; NSpin],
    };
}

/// Selects the projector `1 + sign * γ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sign {
    Minus,
    Plus,
}

impl Sign {
    #[inline(always)]
    fn times(self, u: Unit) -> Unit {
        match self {
            Sign::Plus => u,
            Sign::Minus => u.neg(),
        }
    }
}

/// Whether a link is used as it is or Hermitian-conjugated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinkUse {
    Direct,
    Adjoint,
}

/// For a diagonal gamma, the two rows that `1 + sign * γ` does not annihilate.
#[inline(always)]
fn surviving_rows(g: &Gamma, sign: Sign) -> [usize; 2] {
    let mut rows = [0; 2];
    let mut n = 0;
    for a in 0..NSpin {
        if sign.times(g.val[a]) == Unit::One && n < 2 {
            rows[n] = a;
            n += 1;
        }
    }
    rows
}

// The small helpers below are functions, not closures: `#[inline(always)]` does not reach
// a closure defined inside the function that carries it, and the compiler left such
// closures out of line in the hopping kernel (seen in the generated code).

/// `a + u * b` for color vectors.
#[inline(always)]
fn add_unit<T: Number>(a: &ColorVector<T>, u: Unit, b: &ColorVector<T>) -> ColorVector<T> {
    [
        a[0] + u.times(b[0]),
        a[1] + u.times(b[1]),
        a[2] + u.times(b[2]),
    ]
}

/// `z * v` for a color vector.
#[inline(always)]
fn scale_color<T: Number>(z: Cplx<T>, v: &ColorVector<T>) -> ColorVector<T> {
    [z * v[0], z * v[1], z * v[2]]
}

/// The two independent components of `(1 + sign * γ) ψ`.
#[inline(always)]
pub(crate) fn project<T: Number>(g: &Gamma, sign: Sign, psi: &Spinor<T>) -> HalfSpinor<T> {
    if g.col[0] != 0 {
        HalfSpinor([
            add_unit(&psi.0[0], sign.times(g.val[0]), &psi.0[g.col[0]]),
            add_unit(&psi.0[1], sign.times(g.val[1]), &psi.0[g.col[1]]),
        ])
    } else {
        let rows = surviving_rows(g, sign);
        HalfSpinor([
            add_unit(&psi.0[rows[0]], Unit::One, &psi.0[rows[0]]),
            add_unit(&psi.0[rows[1]], Unit::One, &psi.0[rows[1]]),
        ])
    }
}

/// Transport: bring the neighbor `psi` to this site along one direction. Projects, applies
/// the boundary phase if there is one, and multiplies by the link. Does not touch any output.
#[inline(always)]
pub(crate) fn transport<T: Number>(
    g: &Gamma,
    sign: Sign,
    psi: &Spinor<T>,
    link: &ColorMatrix<T>,
    link_use: LinkUse,
    phase: Option<Cplx<T>>,
) -> HalfSpinor<T> {
    transport_half(&project(g, sign, psi), link, link_use, phase)
}

/// The part of `transport` after the projection: the boundary phase, then the link. Split
/// off so that a projected spinor received from another process is finished with exactly
/// the same arithmetic as a local one.
#[inline(always)]
pub(crate) fn transport_half<T: Number>(
    h: &HalfSpinor<T>,
    link: &ColorMatrix<T>,
    link_use: LinkUse,
    phase: Option<Cplx<T>>,
) -> HalfSpinor<T> {
    let h = match phase {
        Some(z) => h.scale_cplx(z),
        None => *h,
    };
    match link_use {
        LinkUse::Direct => HalfSpinor([link.mul_vec(&h.0[0]), link.mul_vec(&h.0[1])]),
        LinkUse::Adjoint => HalfSpinor([link.adj_mul_vec(&h.0[0]), link.adj_mul_vec(&h.0[1])]),
    }
}

/// Sink for Dslash and hopping terms: rebuild the four-component spinor from a transported
/// half spinor and add it to `acc`. Must be given the same `g` and `sign` as the transport.
#[inline(always)]
pub(crate) fn sink_spinor<T: Number>(
    acc: &mut Spinor<T>,
    h: &HalfSpinor<T>,
    g: &Gamma,
    sign: Sign,
) {
    if g.col[0] != 0 {
        for k in 0..2 {
            let b = g.col[k];
            let u = sign.times(g.val[b]);
            for c in 0..NColor {
                acc.0[k][c] += h.0[k][c];
                acc.0[b][c] += u.times(h.0[k][c]);
            }
        }
    } else {
        let rows = surviving_rows(g, sign);
        for k in 0..2 {
            for c in 0..NColor {
                acc.0[rows[k]][c] += h.0[k][c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Spinor<f64> {
        let mut v = [0.0f64; NColorSpinorReals];
        for (k, x) in v.iter_mut().enumerate() {
            *x = ((k * 7 + 3) % 11) as f64 - 4.5 + 0.25 * k as f64;
        }
        Spinor::from_reals(&v)
    }

    fn compose(a: &Gamma, b: &Gamma) -> Gamma {
        // (a b ψ)_r = a.val[r] * b.val[a.col[r]] * ψ_{b.col[a.col[r]]}
        Gamma {
            col: core::array::from_fn(|r| b.col[a.col[r]]),
            val: core::array::from_fn(|r| a.val[r].mul(b.val[a.col[r]])),
        }
    }

    const IDENTITY: Gamma = Gamma {
        col: [0, 1, 2, 3],
        val: [Unit::One; NSpin],
    };

    fn negated(g: &Gamma) -> Gamma {
        Gamma {
            col: g.col,
            val: core::array::from_fn(|r| g.val[r].neg()),
        }
    }

    #[test]
    fn dirac_matrices_satisfy_the_clifford_algebra() {
        let g = Dirac::GAMMA;
        for mu in 0..4 {
            assert_eq!(compose(&g[mu], &g[mu]), IDENTITY, "gamma_{mu}^2");
            for nu in 0..4 {
                if mu != nu {
                    assert_eq!(compose(&g[mu], &g[nu]), negated(&compose(&g[nu], &g[mu])));
                }
            }
            // Hermitian: val[col[r]] at row col[r] is the conjugate of val[r].
            for r in 0..NSpin {
                assert_eq!(g[mu].col[g[mu].col[r]], r);
                assert_eq!(g[mu].val[g[mu].col[r]], g[mu].val[r].conj());
            }
            assert_eq!(
                compose(&Dirac::GAMMA5, &g[mu]),
                negated(&compose(&g[mu], &Dirac::GAMMA5))
            );
        }
        assert_eq!(compose(&Dirac::GAMMA5, &Dirac::GAMMA5), IDENTITY);
    }

    #[test]
    fn project_then_sink_is_one_plus_sign_gamma() {
        let psi = sample();
        for g in &Dirac::GAMMA {
            for sign in [Sign::Minus, Sign::Plus] {
                let mut got = Spinor::zero();
                sink_spinor(&mut got, &project(g, sign, &psi), g, sign);
                let gpsi = g.apply(&psi);
                let k = if sign == Sign::Plus { -1.0 } else { 1.0 };
                let want = psi.sub_scaled(k, &gpsi);
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn transport_with_identity_link_is_projection() {
        let psi = sample();
        let id = ColorMatrix::identity();
        let g = &Dirac::GAMMA[2];
        for link_use in [LinkUse::Direct, LinkUse::Adjoint] {
            assert_eq!(
                transport(g, Sign::Plus, &psi, &id, link_use, None),
                project(g, Sign::Plus, &psi)
            );
        }
        let minus = transport(
            g,
            Sign::Plus,
            &psi,
            &id,
            LinkUse::Direct,
            Some(Cplx::new(-1.0, 0.0)),
        );
        let plain = project(g, Sign::Plus, &psi);
        for k in 0..2 {
            for c in 0..NColor {
                assert_eq!(minus.0[k][c], -plain.0[k][c]);
            }
        }
    }

    #[test]
    fn packed_hermitian_product_matches_the_dense_one() {
        // A Hermitian matrix H = A + A^† from an arbitrary A, packed and dense.
        let a = |r: usize, c: usize| {
            Cplx::new(0.3 * r as f64 - 0.7 * c as f64, 0.2 + 0.1 * (r * c) as f64)
        };
        let h = |r: usize, c: usize| a(r, c) + a(c, r).conj();
        let mut packed = [0.0f64; HERMITIAN6_REALS];
        let mut k = 6;
        for r in 0..6 {
            packed[r] = h(r, r).re;
            for c in r + 1..6 {
                packed[k] = h(r, c).re;
                packed[k + 1] = h(r, c).im;
                k += 2;
            }
        }
        assert_eq!(k, HERMITIAN6_REALS);
        let v: [Cplx<f64>; 6] =
            core::array::from_fn(|i| Cplx::new(1.0 - 0.4 * i as f64, 0.5 * i as f64 - 1.0));
        let got = hermitian6_mul(&packed, &v);
        for r in 0..6 {
            let mut want = Cplx::ZERO;
            for c in 0..6 {
                want += h(r, c) * v[c];
            }
            assert!((got[r] - want).norm_sqr() < 1e-24);
        }
    }

    #[test]
    fn reals_round_trip() {
        let psi = sample();
        let mut v = [0.0f64; NColorSpinorReals];
        psi.write_reals(&mut v);
        assert_eq!(Spinor::from_reals(&v), psi);
        // spin 2, color 1, imaginary part
        assert_eq!(psi.0[2][1].im, v[2 * (1 + 3 * 2) + 1]);
    }
}
