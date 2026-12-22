//! Arithmetic on small by-value objects: reals, complex numbers, 3x3 color matrices.

mod lanes;
mod spin;

pub use lanes::LaneOf;
pub use lanes::{Lane, Lanes};

pub(crate) use spin::{
    hermitian6_mul, project, sink_spinor, transport, transport_half, HalfSpinor, LinkUse, Sign,
    HERMITIAN6_REALS,
};
pub use spin::{
    Dirac, Gamma, GammaRepre, NCloverReals, NColorSpinorReals, NHalfColorSpinorReals, NSpin,
    NSpinHalf, Spinor, Unit,
};

use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// Number of real components in a complex number; `NComplex` as in cuda_bridge (`base/constant.h`).
#[allow(non_upper_case_globals)]
pub const NComplex: usize = 2;

/// Number of colors, fixed at compile time; `NColor` as in cuda_bridge (`base/constant.h`).
#[allow(non_upper_case_globals)]
pub const NColor: usize = 3;

/// Real elements per color vector (`NComplex * NColor`), `NColorReals` as in cuda_bridge.
#[allow(non_upper_case_globals)]
pub const NColorReals: usize = NComplex * NColor;

/// Real elements per SU(3) gauge link matrix (`NComplex * NColor * NColor`), `NLinkMatrixReals` as in cuda_bridge.
#[allow(non_upper_case_globals)]
pub const NLinkMatrixReals: usize = NComplex * NColor * NColor;

/// What the kernels compute with: a real number, or several of them in lanes
/// (`lanes::Lane`), with the arithmetic the kernels need and nothing else.
pub trait Number:
    Copy
    + core::fmt::Debug
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    const ZERO: Self;
    const ONE: Self;
    /// The value `x`, in every lane if there are several.
    fn from_f64(x: f64) -> Self;
}

/// A single real number: what fields store and reductions read.
pub trait Real: Number + PartialOrd + Div<Output = Self> {
    fn to_f64(self) -> f64;
}

impl Number for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x as f32
    }
}

impl Real for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl Number for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x
    }
}

impl Real for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cplx<T> {
    pub re: T,
    pub im: T,
}

impl<T: Number> Cplx<T> {
    pub const ZERO: Self = Self {
        re: T::ZERO,
        im: T::ZERO,
    };
    pub(crate) const ONE: Self = Self {
        re: T::ONE,
        im: T::ZERO,
    };

    #[inline(always)]
    pub fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    #[inline(always)]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline(always)]
    pub fn norm_sqr(self) -> T {
        self.re * self.re + self.im * self.im
    }
    #[inline(always)]
    pub fn scale(self, a: T) -> Self {
        Self {
            re: self.re * a,
            im: self.im * a,
        }
    }
}

impl<T: Number> Add for Cplx<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
}

impl<T: Number> Sub for Cplx<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}

impl<T: Number> Mul for Cplx<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

impl<T: Real> Div for Cplx<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        let d = o.norm_sqr();
        let n = self * o.conj();
        Self {
            re: n.re / d,
            im: n.im / d,
        }
    }
}

impl<T: Number> Neg for Cplx<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<T: Number> AddAssign for Cplx<T> {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        self.re += o.re;
        self.im += o.im;
    }
}

/// A 3x3 complex matrix in color space, row-major. Not necessarily in SU(3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorMatrix<T>(pub [[Cplx<T>; NColor]; NColor]);

const _: () = assert!(
    NColor == 3,
    "mul_vec and adj_mul_vec are written out for three colors"
);

impl<T: Number> ColorMatrix<T> {
    #[inline(always)]
    pub fn zero() -> Self {
        Self([[Cplx::ZERO; NColor]; NColor])
    }

    #[inline(always)]
    pub fn identity() -> Self {
        let mut m = Self::zero();
        for a in 0..NColor {
            m.0[a][a] = Cplx::ONE;
        }
        m
    }

    /// Build from `2 * NColor * NColor` reals: element (a, b) is at `2 * (a * NColor + b)`, real part first.
    #[inline(always)]
    pub fn from_reals(v: &[T]) -> Self {
        let mut m = Self::zero();
        for a in 0..NColor {
            for b in 0..NColor {
                let k = 2 * (a * NColor + b);
                m.0[a][b] = Cplx::new(v[k], v[k + 1]);
            }
        }
        m
    }

    #[inline(always)]
    pub fn write_reals(&self, v: &mut [T]) {
        for a in 0..NColor {
            for b in 0..NColor {
                let k = 2 * (a * NColor + b);
                v[k] = self.0[a][b].re;
                v[k + 1] = self.0[a][b].im;
            }
        }
    }

    /// Matrix product `self * o`.
    #[inline(always)]
    pub fn mul(&self, o: &Self) -> Self {
        let mut m = Self::zero();
        for a in 0..NColor {
            for b in 0..NColor {
                let mut s = Cplx::ZERO;
                for k in 0..NColor {
                    s += self.0[a][k] * o.0[k][b];
                }
                m.0[a][b] = s;
            }
        }
        m
    }

    /// Hermitian conjugate.
    #[inline(always)]
    pub fn adj(&self) -> Self {
        let mut m = Self::zero();
        for a in 0..NColor {
            for b in 0..NColor {
                m.0[a][b] = self.0[b][a].conj();
            }
        }
        m
    }

    /// `self * v`.
    #[inline(always)]
    pub(crate) fn mul_vec(&self, v: &[Cplx<T>; NColor]) -> [Cplx<T>; NColor] {
        let m = &self.0;
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    /// `self^† * v`, without forming the adjoint.
    #[inline(always)]
    pub(crate) fn adj_mul_vec(&self, v: &[Cplx<T>; NColor]) -> [Cplx<T>; NColor] {
        let m = &self.0;
        [
            m[0][0].conj() * v[0] + m[1][0].conj() * v[1] + m[2][0].conj() * v[2],
            m[0][1].conj() * v[0] + m[1][1].conj() * v[1] + m[2][1].conj() * v[2],
            m[0][2].conj() * v[0] + m[1][2].conj() * v[1] + m[2][2].conj() * v[2],
        ]
    }

    #[inline(always)]
    pub fn add(&self, o: &Self) -> Self {
        Self(core::array::from_fn(|a| {
            core::array::from_fn(|b| self.0[a][b] + o.0[a][b])
        }))
    }

    #[inline(always)]
    pub fn sub(&self, o: &Self) -> Self {
        Self(core::array::from_fn(|a| {
            core::array::from_fn(|b| self.0[a][b] - o.0[a][b])
        }))
    }

    #[inline(always)]
    pub fn scale(&self, k: T) -> Self {
        Self(core::array::from_fn(|a| {
            core::array::from_fn(|b| self.0[a][b].scale(k))
        }))
    }

    #[inline(always)]
    pub fn trace(&self) -> Cplx<T> {
        let mut s = Cplx::ZERO;
        for a in 0..NColor {
            s += self.0[a][a];
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ColorMatrix<f64> {
        let mut v = [0.0f64; 18];
        for (k, x) in v.iter_mut().enumerate() {
            *x = 0.1 * (k as f64 + 1.0) * if k % 3 == 0 { -1.0 } else { 1.0 };
        }
        ColorMatrix::from_reals(&v)
    }

    #[test]
    fn identity_is_neutral() {
        let a = sample();
        assert_eq!(a.mul(&ColorMatrix::identity()), a);
        assert_eq!(ColorMatrix::identity().mul(&a), a);
    }

    #[test]
    fn adjoint_of_product_reverses_order() {
        let a = sample();
        let b = a.mul(&a).adj();
        let lhs = a.mul(&b).adj();
        let rhs = b.adj().mul(&a.adj());
        for i in 0..NColor {
            for j in 0..NColor {
                assert!((lhs.0[i][j] - rhs.0[i][j]).norm_sqr() < 1e-24);
            }
        }
    }

    #[test]
    fn matrix_times_vector_matches_matrix_product() {
        let a = sample();
        let v = [
            Cplx::new(0.3, -1.1),
            Cplx::new(2.0, 0.5),
            Cplx::new(-0.7, 0.9),
        ];
        let mut col = ColorMatrix::zero();
        for (b, z) in v.iter().enumerate() {
            col.0[b][0] = *z;
        }
        let (p, q) = (a.mul(&col), a.adj().mul(&col));
        for b in 0..NColor {
            assert_eq!(a.mul_vec(&v)[b], p.0[b][0]);
            assert_eq!(a.adj_mul_vec(&v)[b], q.0[b][0]);
        }
    }

    #[test]
    fn reals_round_trip() {
        let a = sample();
        let mut v = [0.0f64; 18];
        a.write_reals(&mut v);
        assert_eq!(ColorMatrix::from_reals(&v), a);
    }
}
