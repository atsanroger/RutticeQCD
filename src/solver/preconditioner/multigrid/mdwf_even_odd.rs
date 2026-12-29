//! The multigrid for the even-odd Pauli-Villars operator of Möbius domain-wall fermions
//! (`PvEvenOdd`; the working log (branch `notes`), section 0, "factorized coarse correction").
//!
//! With S the Schur complement of D on the even sites, S_PV that of D_PV, J the injection
//! of the even sites into the whole lattice and J† its adjoint, S⁻¹ = J† D⁻¹ J and
//! S_PV†⁻¹ = J† D_PV†⁻¹ J, so
//!
//! ```text
//!   Ã⁻¹   = C_e S⁻¹ S_PV†⁻¹ C_PV,e†                    (right form)
//!   Ã_L⁻¹ = Q_e⁻¹ S⁻¹ (C_e^(α) C_PV,e^(α)†) S_PV†⁻¹ O_R  (left form, Neff's α)
//! ```
//!
//! (C^(α) = C Q: C_e^(α) C_PV,e^(α)† = C_e Q_e^k C_PV,e†, k = 2 with α in D_PV too, and then
//! O_R = Q_e⁻¹; k = 1 and O_R = 1 with α in D alone). The coarse correction replaces
//! D⁻¹ and D_PV†⁻¹ by their Galerkin inverses P (P†DP)⁻¹ P† and P (P†D_PV†P)⁻¹ P†:
//!
//! ```text
//!   e = O_L J† P (P†DP)⁻¹ P† J M J† P (P†D_PV†P)⁻¹ P† J O_R r,
//! ```
//!
//! with O_L = C_e, M = 1, O_R = C_PV,e† for the right form. P and the two coarse factors
//! are those of the plain operators: one setup serves every α and both forms.
//!
//! P is built from vectors y on the even sites (approximate low modes of Ã): for each,
//! s = (C_e⁻¹ y, −C_o⁻¹ D_oe C_e⁻¹ y), whose image D s lives on the even sites, and
//! t̂ = (J† D s, −(D_PV†)_oo⁻¹ (D_PV†)_oe J† D s), whose image under D_PV† does; with these
//! the correction is exact on the vectors it is built from. The aggregates keep the whole
//! fifth dimension and are split by the chirality of Γ5 = γ5 R; P is stored folded and in
//! single precision.
//!
//! The coarse solves: the quark factor by BiCGStab with the exact inverses of the diagonal
//! blocks as right preconditioner; the Pauli-Villars factor, held as P†D_PV P and applied
//! as its Γ5-adjoint, by MINRES on H = Γ5 (P†D_PV P)† with the block |H_xx|⁻¹. The cycle:
//! y = S b, y += e(b − Ã y), y += S(b − Ã y), S a Chebyshev polynomial in the operator.
//!
//! This file has P and the operator; the cycle is in `mdwf_cycle`, the test vectors that P
//! is built from (low modes, bootstrap) in `mdwf_vectors`.

use super::correction::CoarseSteps;
use super::{Aggregation, Basis, BasisBuilder, CoarseOp, MultigridError, Reflection};
use crate::fermion::{
    Dagger, EvenOdd, FermionOp, HopTerms, Mdwf, MdwfLayout, PvEvenOdd, SplitParity, Variant,
};
use crate::kernel::{Dirac, GammaRepre, NColorSpinorReals};
use crate::solver::{BiCgStab, Minres, Solver, Stop};
use crate::{
    Aos, Coarse, ConvertFrom, EvenOddIndex, Field, Half, Lexical, LinearFn, LinearOp, Parity,
    Spinor, Storage, Vector, F16,
};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

type HalfField<L = Aos, F = f64> = Field<F, Spinor, Half, L>;
type CoarseField<F = f64> = Field<F, Coarse>;

/// P for fields stored as `F`, folded on the fifth dimension, its vectors kept in half
/// precision (as on the device by default) or in single (`basis_precision : single`).
pub enum PvEoBasis<F: Storage = f64> {
    Half(Basis<F, F16>),
    Single(Basis<F, f32>),
}

/// How P keeps its vectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BasisStorage {
    #[default]
    Half,
    Single,
}

/// `$e` with `$b` the `Basis` inside `$basis`, whichever its storage.
macro_rules! on_basis {
    ($basis:expr, $b:ident => $e:expr) => {
        match $basis {
            PvEoBasis::Half($b) => $e,
            PvEoBasis::Single($b) => $e,
        }
    };
}

impl<F: Storage> PvEoBasis<F> {
    pub fn aggregation(&self) -> &Arc<Aggregation> {
        on_basis!(self, b => b.aggregation())
    }

    /// Complex numbers per coarse site.
    pub fn coarse_dim(&self) -> usize {
        on_basis!(self, b => b.coarse_dim())
    }

    pub fn num_test_vectors(&self) -> usize {
        on_basis!(self, b => b.num_test_vectors())
    }

    /// Whether the basis is split: P_q for the quark factor, P_v for the Pauli-Villars one.
    pub fn is_split(&self) -> bool {
        on_basis!(self, b => b.pv.is_some())
    }

    /// Whether P keeps only half of the fifth dimension (always, as built here).
    pub fn is_folded(&self) -> bool {
        on_basis!(self, b => b.is_folded())
    }

    pub fn coarse_field(&self, num_vectors: usize) -> CoarseField<F> {
        on_basis!(self, b => b.coarse_field(num_vectors))
    }

    pub fn restrict(&self, coarse: &mut CoarseField<F>, fine: &Field<F, Spinor>) {
        on_basis!(self, b => b.restrict(coarse, fine))
    }

    pub fn restrict_half(
        &self,
        coarse: &mut CoarseField<F>,
        half: &HalfField<Aos, F>,
        index: &EvenOddIndex,
    ) {
        on_basis!(self, b => b.restrict_half(coarse, half, index))
    }

    pub fn prolong(&self, fine: &mut Field<F, Spinor>, coarse: &CoarseField<F>) {
        on_basis!(self, b => b.prolong(fine, coarse))
    }

    pub fn prolong_half(
        &self,
        half: &mut HalfField<Aos, F>,
        coarse: &CoarseField<F>,
        index: &EvenOddIndex,
    ) {
        on_basis!(self, b => b.prolong_half(half, coarse, index))
    }

    /// `coarse_field` of the Pauli-Villars factor: on P_v of a split basis, else on P.
    pub(crate) fn pv_coarse_field(&self, num_vectors: usize) -> CoarseField<F> {
        on_basis!(self, b => b.pv_basis().coarse_field(num_vectors))
    }

    /// `restrict_half` with P_v.
    pub(crate) fn restrict_half_pv(
        &self,
        coarse: &mut CoarseField<F>,
        half: &HalfField<Aos, F>,
        index: &EvenOddIndex,
    ) {
        on_basis!(self, b => b.pv_basis().restrict_half(coarse, half, index))
    }

    /// `prolong_half` with P_v.
    pub(crate) fn prolong_half_pv(
        &self,
        half: &mut HalfField<Aos, F>,
        coarse: &CoarseField<F>,
        index: &EvenOddIndex,
    ) {
        on_basis!(self, b => b.pv_basis().prolong_half(half, coarse, index))
    }

    /// P†AP for the operator `op` (`CoarseOp::build`).
    pub fn coarse_op<O: HopTerms<Field<F, Spinor>>>(
        &self,
        op: &O,
        work: &mut O::Work,
    ) -> CoarseOp<F> {
        on_basis!(self, b => CoarseOp::build(op, work, b))
    }

    /// P_v† D_PV P_v for the Pauli-Villars operator `op` (P† D_PV P on a shared basis).
    pub fn coarse_op_pv<O: HopTerms<Field<F, Spinor>>>(
        &self,
        op: &O,
        work: &mut O::Work,
    ) -> CoarseOp<F> {
        on_basis!(self, b => CoarseOp::build(op, work, b.pv_basis()))
    }

    /// P† D B5⁻¹ P for the quark operator `op`, its coarse operator on a split basis. D B5⁻¹ is
    /// Γ5-Hermitian (Γ5 D† Γ5 = B5 D B5⁻¹), so its adjoint is Γ5 of it as for D itself.
    pub fn coarse_op_of_d_b<G: GammaRepre>(
        &self,
        op: &Mdwf<F, G>,
        work: &mut <Mdwf<F, G> as FermionOp<Field<F, Spinor>>>::Work,
    ) -> Result<CoarseOp<F>, MultigridError> {
        let mut b5_inv =
            super::correction::FnMap(|out: &mut Field<F, Spinor>, inp: &Field<F, Spinor>| {
                op.mult_b5(out, inp, true)
            });
        let built =
            on_basis!(self, b => CoarseOp::build_with(op, work, b, Some(&mut b5_inv), false))?;
        Ok(built.with_gamma5_adjoint())
    }
}

/// Which full-lattice vectors P is made of, for each y_j (`diag::basis_lifts`): `st`
/// {s_j, t̂_j} (the method), `sds` {s_j, D s_j}, where D s_j = J J† D s_j vanishes on the odd
/// sites, or `s` {s_j} alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifts {
    ST,
    SDs,
    S,
}

impl Lifts {
    pub fn from_env() -> Self {
        match crate::diag::basis_lifts() {
            None | Some(0) => Lifts::ST,
            Some(1) => Lifts::SDs,
            _ => Lifts::S,
        }
    }

    /// The columns of P for n vectors y.
    pub fn columns(self, n: usize) -> usize {
        match self {
            Lifts::S => n,
            Lifts::ST | Lifts::SDs => 2 * n,
        }
    }
}

/// Where `lifted_vectors` takes the y_j from, `chunk` of them at a time: the fields themselves,
/// or (on the device) the copy on the host, so that only a chunk is on the device.
pub(crate) trait LiftSource<H> {
    fn count(&self) -> usize;
    /// The vectors `range`.
    fn chunk(&self, range: std::ops::Range<usize>) -> H;
}

impl<H: Vector> LiftSource<H> for H {
    fn count(&self) -> usize {
        self.num_vectors()
    }
    fn chunk(&self, range: std::ops::Range<usize>) -> H {
        self.select(&range.collect::<Vec<_>>())
    }
}

/// The vectors s_j and t̂_j on the whole lattice of the vectors y_j on the even sites (see the
/// top of the file), on every backend: `chunk` of the j at a time, `visit(j, s)` getting the s
/// of y_j .. y_(j+k−1) and `visit(n + j, t̂)` their t̂, in fields like `whole`. With
/// `unit_sites`, s is scaled to |s|² = `unit_sites` before t̂ is made of it, as P keeps its
/// vectors (`BasisBuilder::add`): P is the same, and its parts stay far from the smallest
/// numbers of half precision.
pub(crate) fn lifted_vectors<O, V, H, S, Y>(
    (op, pv): (&O, &O),
    split: &S,
    whole: &V,
    y: &Y,
    chunk: usize,
    unit_sites: Option<f64>,
    mut visit: impl FnMut(usize, &V),
) where
    O: EvenOdd<H> + FermionOp<V>,
    V: Vector,
    H: Vector,
    S: SplitParity<V, H>,
    Y: LiftSource<H> + ?Sized,
{
    let n = y.count();
    let (mut work, mut work_pv) = (op.even_odd_work(), pv.even_odd_work());
    let mut full_work = op.work();
    let lifts = Lifts::from_env();
    let all: Vec<usize> = (0..n).collect();
    for which in all.chunks(chunk.max(1)) {
        let nv = which.len();
        let minus = vec![-1.0; nv];
        let yj = y.chunk(which[0]..which[0] + nv);
        // `lift` holds s, then t̂ in the same fields.
        let mut lift = whole.zeros_with(nv);
        let mut x_e = split.half_like(&lift, Parity::Even);
        let mut odd_work = split.half_like(&lift, Parity::Odd);
        let mut x_o = odd_work.zeros_like();
        // s = (C_e⁻¹ y, −C_o⁻¹ D_oe C_e⁻¹ y)
        op.diag_inv(&mut work, &mut x_e, &yj, Parity::Even, Dagger::No);
        op.hop(&mut work, &mut odd_work, &x_e, Parity::Odd, Dagger::No);
        op.diag_inv(&mut work, &mut x_o, &odd_work, Parity::Odd, Dagger::No);
        x_o.scale(&minus);
        split.insert(&mut lift, &x_e);
        split.insert(&mut lift, &x_o);
        if let Some(sites) = unit_sites {
            to_unit_sites(&mut lift, sites);
        }
        visit(which[0], &lift);
        // t̂ = (J† D s, −(D_PV†)_oo⁻¹ (D_PV†)_oe J† D s), in the fields of `lift`
        let mut d_s = lift.zeros_like();
        op.mult(&mut full_work, &mut d_s, &lift, Variant::D);
        match lifts {
            Lifts::S => continue,
            Lifts::SDs => {
                if let Some(sites) = unit_sites {
                    to_unit_sites(&mut d_s, sites);
                }
                visit(n + which[0], &d_s);
                continue;
            }
            Lifts::ST => {}
        }
        split.extract(&mut x_e, &d_s, Parity::Even);
        drop(d_s);
        pv.hop(&mut work_pv, &mut odd_work, &x_e, Parity::Odd, Dagger::Yes);
        pv.diag_inv(&mut work_pv, &mut x_o, &odd_work, Parity::Odd, Dagger::Yes);
        x_o.scale(&minus);
        split.insert(&mut lift, &x_e);
        split.insert(&mut lift, &x_o);
        if let Some(sites) = unit_sites {
            to_unit_sites(&mut lift, sites);
        }
        visit(n + which[0], &lift);
    }
}

/// The numbering of the sites of each parity of `op`.
fn index_of<F: Storage, G: GammaRepre>(op: &Mdwf<F, G>) -> &Arc<EvenOddIndex> {
    op.even_odd_index().expect("an even-odd decomposition")
}

/// Every vector of `v` scaled to |v_j|² = `sites`.
fn to_unit_sites<V: Vector>(v: &mut V, sites: f64) {
    let mut norms = vec![0.0; v.num_vectors()];
    v.norm_sqr(&mut norms);
    let scales: Vec<f64> = norms
        .iter()
        .map(|n| if *n > 0.0 { (sites / n).sqrt() } else { 1.0 })
        .collect();
    v.scale(&scales);
}

/// Which P the domain-wall multigrid makes (the multigrid note, Sec. III).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BasisKind {
    /// One P for both factors, of the s and t̂ lifts; the quark factor coarsened as P† D P.
    #[default]
    Shared,
    /// P_q of the B s lifts for the quark factor, coarsened as P_q† D B⁻¹ P_q with
    /// B = b − cY, and P_v of the t̂ lifts for the Pauli-Villars factor (`Basis::pv`).
    Split,
}

/// The prolongation from vectors `y` on the even sites (see the top of the file): 2 n
/// test vectors for n vectors in `y`, on the aggregates `agg`.
pub fn pv_eo_basis<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    agg: &Arc<Aggregation>,
    y: &HalfField<Aos, F>,
) -> Result<PvEoBasis<F>, MultigridError> {
    pv_eo_basis_kind(op, pv, agg, y, BasisKind::Shared)
}

/// `pv_eo_basis` of the kind `kind`: shared, or split into P_q of the B5 s lifts and P_v of
/// the t̂ lifts.
pub fn pv_eo_basis_kind<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    agg: &Arc<Aggregation>,
    y: &HalfField<Aos, F>,
    kind: BasisKind,
) -> Result<PvEoBasis<F>, MultigridError> {
    pv_eo_basis_stored(op, pv, agg, y, BasisStorage::Half, kind)
}

/// `pv_eo_basis` of the kind `kind`, with P kept as `storage` says.
pub fn pv_eo_basis_stored<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    agg: &Arc<Aggregation>,
    y: &HalfField<Aos, F>,
    storage: BasisStorage,
    kind: BasisKind,
) -> Result<PvEoBasis<F>, MultigridError> {
    fn built<F: Storage, S: Storage, G: GammaRepre>(
        op: &Mdwf<F, G>,
        pv: &Mdwf<F, G>,
        agg: &Arc<Aggregation>,
        y: &HalfField<Aos, F>,
        kind: BasisKind,
    ) -> Result<Basis<F, S>, MultigridError> {
        let lat = agg.fine_lattice().clone();
        let n = y.num_vectors();
        // Split (as `DeviceBasis::pv_eo`): P_q of the B s (n columns) and P_v of the t̂
        // (n columns).
        let split = kind == BasisKind::Split;
        if split && Lifts::from_env() != Lifts::ST {
            return Err(MultigridError::Backend(
                "MultiGrid.basis : Split needs the s and t-hat lifts (unset RUTTICE_BASIS_LIFTS)"
                    .into(),
            ));
        }
        let columns = match split {
            true => n,
            false => Lifts::from_env().columns(n),
        };
        let new = |columns| BasisBuilder::<F, S>::new(agg, columns).folded(Reflection(G::GAMMA5));
        let (mut builder, mut builder_v) = (new(columns), split.then(|| new(n)));
        let mut work = op.work();
        let whole = Field::<F, Spinor>::with_shape(&lat, NColorSpinorReals, op.params().ls, 1, 1);
        // B5 s as in the multigrid note.
        #[allow(non_snake_case)]
        let (mut g5, mut B5_s) = (whole.zeros_like(), whole.zeros_like());
        let sites = Some(lat.num_global_sites() as f64);
        lifted_vectors(
            (op, pv),
            &**index_of(op),
            &whole,
            y,
            1,
            sites,
            |i, v| match (&mut builder_v, i < n) {
                (Some(bv), false) => {
                    op.mult_gamma5(&mut work, &mut g5, v);
                    bv.add(i - n, v, &g5);
                }
                (Some(_), true) => {
                    op.mult_b5(&mut B5_s, v, false);
                    op.mult_gamma5(&mut work, &mut g5, &B5_s);
                    builder.add(i, &B5_s, &g5);
                }
                _ => {
                    op.mult_gamma5(&mut work, &mut g5, v);
                    builder.add(i, v, &g5);
                }
            },
        );
        let mut basis = builder.finish()?;
        if let Some(bv) = builder_v {
            basis.pv = Some(Box::new(bv.finish()?));
        }
        Ok(basis)
    }
    Ok(match storage {
        BasisStorage::Half => PvEoBasis::Half(built(op, pv, agg, y, kind)?),
        BasisStorage::Single => PvEoBasis::Single(built(op, pv, agg, y, kind)?),
    })
}

/// The vectors s_j and t̂_j the basis was built from, restricted to the coarse lattice
/// (P† s_j, P† t̂_j): the test vectors of the levels below it (`PvEoCycle::add_levels`).
pub fn pv_eo_coarse_vectors<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    basis: &PvEoBasis<F>,
    y: &HalfField<Aos, F>,
) -> Vec<CoarseField> {
    let lat = basis.aggregation().fine_lattice().clone();
    let n = y.num_vectors();
    // Split (as `DeviceBasis::pv_eo_coarse_vectors`): the levels of the quark factor from
    // P_q† B5 s alone.
    let split = basis.is_split();
    let columns = match split {
        true => n,
        false => Lifts::from_env().columns(n),
    };
    let mut restricted: Vec<Option<CoarseField>> = (0..columns).map(|_| None).collect();
    let whole = Field::<F, Spinor>::with_shape(&lat, NColorSpinorReals, op.params().ls, 1, 1);
    // B5 s as in the multigrid note.
    #[allow(non_snake_case)]
    let mut B5_s = whole.zeros_like();
    lifted_vectors((op, pv), &**index_of(op), &whole, y, 1, None, |i, v| {
        if split && i >= n {
            return;
        }
        let mut c = basis.coarse_field(1);
        if split {
            op.mult_b5(&mut B5_s, v, false);
            basis.restrict(&mut c, &B5_s);
        } else {
            basis.restrict(&mut c, v);
        }
        let mut d = coarse_field::<f64, F>(basis, 1);
        d.convert_from(&c);
        restricted[i] = Some(d);
    });
    restricted
        .into_iter()
        .map(|c| c.expect("every vector visited"))
        .collect()
}

/// The Krylov solver of a coarse factor, right-preconditioned by the inverses of its
/// diagonal blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoarseKrylov {
    BiCgStab,
    /// Flexible GCR keeping the last `k` directions.
    Gcr {
        k: usize,
    },
    /// MINRES on the Γ5-Hermitian form H = Γ5 (Γ5 A Γ5) with the block |H_xx|⁻¹: only for the
    /// second (Pauli-Villars) factor, and exact only where A† = Γ5 A Γ5, which for Möbius
    /// domain-wall fermions holds approximately.
    Minres,
}

/// How a coarse factor A is solved: by a Krylov solver on A (`CoarseKrylov`), or by CG on the
/// regularized normal equations (A†A + ε) w = A† g on all coarse sites, which against A⁻¹ g
/// multiplies the component along a right singular vector of A by σ²/(σ² + ε).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FactorSolve {
    Krylov(CoarseKrylov),
    Regularized { eps: f64 },
}

impl FactorSolve {
    /// ε of the regularized solve, if it is one.
    pub fn regularized(self) -> Option<f64> {
        match self {
            FactorSolve::Regularized { eps } => Some(eps),
            FactorSolve::Krylov(_) => None,
        }
    }

    /// The Krylov solver, if it is one.
    pub fn krylov(self) -> Option<CoarseKrylov> {
        match self {
            FactorSolve::Krylov(k) => Some(k),
            FactorSolve::Regularized { .. } => None,
        }
    }
}

impl From<CoarseKrylov> for FactorSolve {
    fn from(k: CoarseKrylov) -> Self {
        FactorSolve::Krylov(k)
    }
}

/// `solve == CoarseKrylov::Minres`: whether the factor is solved by that Krylov solver.
impl PartialEq<CoarseKrylov> for FactorSolve {
    fn eq(&self, other: &CoarseKrylov) -> bool {
        matches!(self, FactorSolve::Krylov(k) if k == other)
    }
}

/// x = A⁻¹ b approximately by kind, preconditioned by m, from x = 0 (inner solves: no
/// application of A for the first residual nor for a last one); not reaching the tolerance
/// is not an error. Its steps go to `steps`, for the factor named there.
pub(crate) fn coarse_solve<V: Vector>(
    (steps, factor): (&CoarseSteps, &'static str),
    kind: CoarseKrylov,
    stop: Stop,
    a: &mut dyn LinearFn<V>,
    m: Option<&mut dyn LinearFn<V>>,
    x: &mut V,
    b: &V,
) {
    let solver = match kind {
        CoarseKrylov::BiCgStab => "BiCGStab",
        CoarseKrylov::Gcr { .. } => "GCR",
        CoarseKrylov::Minres => "MINRES",
    };
    let a = &mut steps.watch(factor, solver, a);
    let _ = match kind {
        CoarseKrylov::BiCgStab => BiCgStab::inner(stop).solve(a, m, x, b),
        CoarseKrylov::Gcr { k } => crate::solver::Gcr::new(stop, k).solve(a, m, x, b),
        CoarseKrylov::Minres => Minres::inner(stop).solve(a, m, x, b),
    };
}

/// Settings of the cycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PvEoParams {
    /// Steps of the Chebyshev smoother (applications of the operator: one fewer).
    pub chebyshev_steps: usize,
    /// The smoother acts on [hi/ratio, hi], hi = 1.1 |λ_max|.
    pub chebyshev_ratio: f64,
    /// The solve of the quark factor stops at |r|²/|b|² below this ...
    pub coarse_tolerance_sqr: f64,
    /// ... or after this many iterations;
    pub coarse_max_iterations: usize,
    /// that of the second factor likewise (MINRES: in its own norm).
    pub pv_tolerance_sqr: f64,
    pub pv_max_iterations: usize,
    /// The coarse factors are solved on the even coarse sites (the Schur complement, see
    /// `CoarseOp`) where the coarse lattice allows it: the quark factor, with or without
    /// levels below it, and the second factor when it is solved by MINRES.
    pub coarse_even_odd: bool,
    /// On a device, the matrices of the coarse operators in half precision, with the coarse solves
    /// in single precision. The CPU keeps them in the precision of the solves.
    pub coarse_matrices_half: bool,
    /// The solve of the quark factor P†DP (not by `Minres`; regularized in the adjoint
    /// cycle, whose first factor is the Pauli-Villars one) ...
    pub d_solver: FactorSolve,
    /// ... and that of the second factor, P†D_PV†P (P†D†P for the normal equations).
    pub pv_solver: FactorSolve,
    /// Steps of the power iteration for |λ_max|, from a random vector with this seed.
    pub power_steps: usize,
    pub seed: u64,
    /// For tests: the factors between the two coarse solves applied on the fine lattice
    /// (prolong, O_M, restrict) in place of the coarse matrices M_c = P_q† J O_M J† P_v.
    pub middle_on_fine: bool,
    /// The least squares after the solve of the quark factor; not in the cycle of the bootstrap.
    pub least_squares: LeastSquaresParams,
}

/// The least squares on the lowest directions of the quark coarse operator P†DP, which put right
/// the coarse solution where it is far from the best one (none by default).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeastSquaresParams {
    /// The lowest right singular vectors taken; 0 leaves the least squares out.
    pub directions: usize,
    /// They are made by this many rounds of inverse iteration on twice as many vectors ...
    pub rounds: usize,
    /// ... with coarse solves to |r|²/|b|² below this.
    pub tolerance_sqr: f64,
    /// Only the directions y with |S J† P y| above this times |D_c y| are put right.
    pub minimum_ratio: f64,
    /// The same with |y| in place of |D_c y|, instead of `minimum_ratio` where it is above 0.
    pub minimum_image: f64,
}

impl Default for LeastSquaresParams {
    fn default() -> Self {
        Self {
            directions: 0,
            rounds: 8,
            tolerance_sqr: 1e-8,
            minimum_ratio: 0.0,
            minimum_image: 0.0,
        }
    }
}

impl PvEoParams {
    /// Whether the coarse parts made with these settings are those made with `other`: the least
    /// squares add to the parts and change none of them.
    pub(crate) fn same_parts(&self, other: &Self) -> bool {
        let without = |p: &Self| Self {
            least_squares: LeastSquaresParams::default(),
            ..*p
        };
        without(self) == without(other)
    }
}

impl Default for PvEoParams {
    /// The settings of the M5 = 1.0 (stout 0.1 × 3) runs: Chebyshev 8 steps on [hi/10, hi],
    /// coarse solves to 1e-2, the quark factor by BiCGStab, the Pauli-Villars one by CG on its
    /// regularized normal equations, ε = 1e-3.
    /// M5 = 1.8 without smearing takes 12 steps on [hi/30, hi]; the smoother is not chosen
    /// from the operator: with 5 steps on [hi/30, hi] the stout 12⁴ solves at m = 0.001
    /// stagnate (|r|² about 1e-5 after 2000 GCR(32) steps, 13 with 8 on [hi/10, hi]).
    fn default() -> Self {
        Self {
            chebyshev_steps: 8,
            chebyshev_ratio: 10.0,
            coarse_tolerance_sqr: 1e-2,
            coarse_max_iterations: 2000,
            pv_tolerance_sqr: 1e-2,
            pv_max_iterations: 2000,
            coarse_even_odd: true,
            coarse_matrices_half: false,
            d_solver: FactorSolve::Krylov(CoarseKrylov::BiCgStab),
            pv_solver: FactorSolve::Regularized { eps: 1e-3 },
            power_steps: 50,
            seed: 5,
            middle_on_fine: false,
            least_squares: LeastSquaresParams::default(),
        }
    }
}

/// The operator of a cycle (`PvEoCycle::operator`), shared with the solver the cycle preconditions,
/// so that the two do not each hold its work fields.
pub struct SharedOperator<'a, G: GammaRepre = Dirac, L: MdwfLayout<F> = Aos, F: Storage = f64>(
    Rc<RefCell<PvEvenOdd<'a, F, G, L>>>,
);

impl<G: GammaRepre, L: MdwfLayout<F>, F: Storage> Clone for SharedOperator<'_, G, L, F> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<'a, G: GammaRepre, L: MdwfLayout<F>, F: Storage> SharedOperator<'a, G, L, F> {
    pub fn new(a: PvEvenOdd<'a, F, G, L>) -> Self {
        Self(Rc::new(RefCell::new(a)))
    }

    /// See `PvEvenOdd::keep_true_residual`.
    pub fn keep_true_residual(&self) {
        self.0.borrow_mut().keep_true_residual();
    }

    /// See `PvEvenOdd::right_hand_side`.
    pub fn right_hand_side(&self, rhs: &mut HalfField<L, F>, b: &Field<F, Spinor, Lexical, L>) {
        self.0.borrow_mut().right_hand_side(rhs, b);
    }

    /// See `PvEvenOdd::solution`.
    pub fn solution(
        &self,
        x: &mut Field<F, Spinor, Lexical, L>,
        y: &HalfField<L, F>,
        b: &Field<F, Spinor, Lexical, L>,
    ) {
        self.0.borrow_mut().solution(x, y, b);
    }
}

impl<G: GammaRepre, L: MdwfLayout<F>, F: Storage> LinearFn<HalfField<L, F>>
    for SharedOperator<'_, G, L, F>
{
    fn mult(&mut self, out: &mut HalfField<L, F>, inp: &HalfField<L, F>) {
        self.0.borrow_mut().mult(out, inp);
    }
    fn has_true_residual(&self) -> bool {
        self.0.borrow().has_true_residual()
    }
    fn true_residual(&mut self, x: &HalfField<L, F>) -> Option<Vec<f64>> {
        self.0.borrow_mut().true_residual(x)
    }
}

impl<G: GammaRepre, L: MdwfLayout<F>, F: Storage> LinearOp<HalfField<L, F>>
    for SharedOperator<'_, G, L, F>
{
    fn mult_dag(&mut self, out: &mut HalfField<L, F>, inp: &HalfField<L, F>) {
        self.0.borrow_mut().mult_dag(out, inp);
    }
}

/// A zero field on the coarse lattice of `basis`, stored as `T`.
pub(super) fn coarse_field<T: Storage, F: Storage>(
    basis: &PvEoBasis<F>,
    num_vectors: usize,
) -> Field<T, Coarse> {
    Field::with_shape(
        basis.aggregation().coarse_lattice(),
        2 * basis.coarse_dim(),
        1,
        num_vectors,
        1,
    )
}
