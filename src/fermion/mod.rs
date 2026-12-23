//! Fermion operators. One fermion per folder; even-odd preconditioning (`even_odd`) is
//! written once for all of them.

mod clover;
mod even_odd;
mod mdwf;
mod single;
mod wilson;

pub use clover::{Clover, CloverDiag, CloverParams, CloverSimd};
pub use single::{SingleAll, SingleEven, SingleOperator};

pub(crate) use even_odd::adjoint_by_gamma5_even;
pub use even_odd::{
    adjoint_by_gamma5, adjoint_right_hand_side, adjoint_solution, hop_then_of_blocks,
    inverse_hops_twice_of, schur_factor, solve_even_odd, AfterQ, Dagger, EoForm, EvenOdd, OnParity,
    PvRatio, Schur, SchurFactor, SplitParity, Then,
};
// Used only by the D-dagger experiment of the device app.
#[cfg(feature = "cuda-bridge")]
pub(crate) use even_odd::{adjoint_by_gamma5_finish, adjoint_by_gamma5_rhs};
pub use wilson::links_in_su3;
#[cfg(feature = "cuda-bridge")]
pub(crate) use wilson::{first_not_su3, SU3_TOLERANCE};

pub use mdwf::{
    Mdwf, MdwfAt, MdwfHalfWork, MdwfLayout, MdwfParams, MdwfWork, PvEvenOdd, PvPreconditioned,
    SiteInverse, MAX_LS,
};

pub use wilson::{fifth_hop, neff_q, Fifth};
pub use wilson::{
    After, DiagTerm, LinkFormat, UnitDiag, Wilson, WilsonLayout, WilsonOp, WilsonParams,
    WilsonSimd, WilsonWork,
};

use crate::{Field, Gauge, LinearFn, LinearOp, Vector};
use std::fmt;

/// What a fused kernel can do in a single sweep. Products such as D†D are compositions,
/// not variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    D,
    /// D† = γ5 D γ5.
    Dagger,
    /// γ5 D.
    Gamma5D,
}

impl Variant {
    /// The variant that applies the Hermitian conjugate.
    pub fn dagger(self) -> Self {
        match self {
            Variant::D => Variant::Dagger,
            Variant::Dagger => Variant::D,
            Variant::Gamma5D => Variant::Gamma5D,
        }
    }
}

#[derive(Debug)]
pub enum GaugeError {
    /// The gauge field lives on a different lattice than the operator.
    LatticeMismatch,
    /// The site-diagonal block of the operator could not be inverted at this site.
    SingularDiagonal { site: usize },
    /// The operator keeps two rows of each link, which needs links in SU(3), and this one
    /// is not: `deviation` is how far it is from unitary with unit determinant.
    NotSpecialUnitary {
        mu: usize,
        site: usize,
        deviation: f64,
    },
    /// As `NotSpecialUnitary`, the link on another process.
    NotSpecialUnitaryElsewhere,
}

impl fmt::Display for GaugeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GaugeError::LatticeMismatch => {
                write!(f, "gauge field and operator are on different lattices")
            }
            GaugeError::SingularDiagonal { site } => {
                write!(f, "the site-diagonal block is singular at site {site}")
            }
            GaugeError::NotSpecialUnitary {
                mu,
                site,
                deviation,
            } => write!(
                f,
                "the link in direction {mu} at site {site} is not in SU(3) (off by {deviation:e}), so two rows of it are not enough; keep whole links (su3_recon 18 or auto)"
            ),
            GaugeError::NotSpecialUnitaryElsewhere => write!(
                f,
                "a link on another process is not in SU(3), so two rows of the links are not enough; keep whole links (su3_recon 18 or auto)"
            ),
        }
    }
}

impl std::error::Error for GaugeError {}

/// How the operators of the device keep the links (`su3_recon` in the parameter files, the
/// number of reals kept per link as in QUDA). A link in SU(3) is fixed by its first two rows:
/// the third is the conjugate of their cross product.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Su3Recon {
    /// Two rows where every link of the lattice is in SU(3) (to `1e-10`), else whole links.
    #[default]
    Auto,
    /// Two rows, the third rebuilt where a link is read; links not in SU(3) are refused.
    Twelve,
    /// Whole links.
    Eighteen,
}

impl<'de> serde::Deserialize<'de> for Su3Recon {
    /// `auto` (in any case), `12` or `18`, the numbers also in quotes.
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Written {
            Number(u64),
            Word(String),
        }
        let word = match Written::deserialize(d)? {
            Written::Number(n) => n.to_string(),
            Written::Word(w) => w.trim().to_ascii_lowercase(),
        };
        match word.as_str() {
            "auto" => Ok(Su3Recon::Auto),
            "12" => Ok(Su3Recon::Twelve),
            "18" => Ok(Su3Recon::Eighteen),
            _ => Err(serde::de::Error::custom(format!(
                "su3_recon : {word} is not auto, 12 (two rows of each link, the third rebuilt) or 18 (whole links)"
            ))),
        }
    }
}

/// A fermion operator. The operator itself is read-only while in use; scratch space lives
/// in `Work`, so several users can apply the same operator at once.
pub trait FermionOp<V> {
    type Work;
    fn work(&self) -> Self::Work;
    /// Takes the canonical `f64` gauge field and converts it to the operator's own format.
    fn set_gauge(&mut self, u: &Field<f64, Gauge>) -> Result<(), GaugeError>;
    /// `out = M inp` for the chosen variant.
    fn mult(&self, work: &mut Self::Work, out: &mut V, inp: &V, variant: Variant);
    /// Floating-point operations of one `mult` per site and per vector, for reporting
    /// speed as GFlops.
    fn flops_per_site(&self) -> usize;
}

/// The pieces of the operator, one direction at a time. Needed by the fermion force and by
/// multigrid coarsening, and the reference that fused kernels are checked against.
pub trait HopTerms<V>: FermionOp<V> {
    /// `out += (1 - γ_mu) U_mu(x) inp(x + mu)`.
    fn hop_forward(&self, work: &mut Self::Work, mu: usize, out: &mut V, inp: &V);
    /// `out += (1 + γ_mu) U_mu(x - mu)^† inp(x - mu)`.
    fn hop_backward(&self, work: &mut Self::Work, mu: usize, out: &mut V, inp: &V);
    /// `out += (site-diagonal part) inp`.
    fn mult_diag(&self, work: &mut Self::Work, out: &mut V, inp: &V);
    /// `out = γ5 inp`.
    fn mult_gamma5(&self, work: &mut Self::Work, out: &mut V, inp: &V);
    /// The coefficient of the hopping terms in D: `D = diag + hop_coefficient * Σ hops`.
    fn hop_coefficient(&self) -> f64;
    /// The eight hops of `inp` one after the other: `neighbor(mu, dir, hop)`, `hop` that hop of `inp`
    /// alone (`hop_forward` or `hop_backward` from zero), made in `out`, as far as it is wanted:
    /// on the sites x with `wanted(mu, dir, x)` (it may be anything on the others). An operator
    /// whose hops act on a field made from `inp` (`Mdwf`: b − c Y of it) makes that field once
    /// for all eight, and may leave out the sites not wanted.
    fn each_hop(
        &self,
        work: &mut Self::Work,
        out: &mut V,
        inp: &V,
        wanted: &(dyn Fn(usize, crate::Direction, usize) -> bool + Sync),
        neighbor: &mut dyn FnMut(usize, crate::Direction, &V),
    ) where
        V: Vector,
    {
        // Every site: what is wanted is there.
        let _ = wanted;
        for mu in 0..crate::NDim {
            for dir in [crate::Direction::Forward, crate::Direction::Backward] {
                out.set_zero();
                match dir {
                    crate::Direction::Forward => self.hop_forward(work, mu, out, inp),
                    crate::Direction::Backward => self.hop_backward(work, mu, out, inp),
                }
                neighbor(mu, dir, out);
            }
        }
    }
}

/// A fermion operator fixed to one variant, with its own scratch space. This is what
/// solvers and combinators see.
///
/// It borrows the operator, so several can exist at once (an outer solver and an inner
/// smoother sharing one operator and one copy of the gauge field), and the gauge field
/// cannot be replaced while any of them is alive:
///
/// ```
/// use ruttice::{Boundary, Field, Gauge, Lattice};
/// use ruttice::fermion::{Bound, FermionOp, Variant, Wilson, WilsonParams};
///
/// let lat = Lattice::single_node([2, 2, 2, 2]);
/// let u = Field::<f64, Gauge>::gauge(&lat);
/// let params = WilsonParams { kappa: 0.1, boundary: [Boundary::Periodic; 4] };
/// let mut op = Wilson::<f64>::new(&lat, params);
/// op.set_gauge(&u).unwrap();
/// {
///     let _outer = Bound::new(&op, Variant::D);
///     let _inner = Bound::new(&op, Variant::Dagger);
/// }
/// op.set_gauge(&u).unwrap(); // fine: both bindings are gone
/// ```
///
/// ```compile_fail,E0502
/// use ruttice::{Boundary, Field, Gauge, Lattice};
/// use ruttice::fermion::{Bound, FermionOp, Variant, Wilson, WilsonParams};
///
/// let lat = Lattice::single_node([2, 2, 2, 2]);
/// let u = Field::<f64, Gauge>::gauge(&lat);
/// let params = WilsonParams { kappa: 0.1, boundary: [Boundary::Periodic; 4] };
/// let mut op = Wilson::<f64>::new(&lat, params);
/// op.set_gauge(&u).unwrap();
/// let bound = Bound::new(&op, Variant::D);
/// op.set_gauge(&u).unwrap(); // rejected: `op` is still borrowed by `bound`
/// drop(bound);
/// ```
pub struct Bound<'a, F: FermionOp<V>, V> {
    op: &'a F,
    work: F::Work,
    variant: Variant,
}

impl<'a, F: FermionOp<V>, V> Bound<'a, F, V> {
    pub fn new(op: &'a F, variant: Variant) -> Self {
        Self {
            op,
            work: op.work(),
            variant,
        }
    }
}

impl<F: FermionOp<V>, V: Vector> LinearFn<V> for Bound<'_, F, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        self.op.mult(&mut self.work, out, inp, self.variant);
    }
}

impl<F: FermionOp<V>, V: Vector> LinearOp<V> for Bound<'_, F, V> {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        self.op
            .mult(&mut self.work, out, inp, self.variant.dagger());
    }
}
