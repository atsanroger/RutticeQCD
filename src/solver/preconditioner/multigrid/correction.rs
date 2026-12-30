//! The coarse correction of the multigrid for the even-odd Pauli-Villars operator of Möbius
//! domain-wall fermions (the top of `mdwf_even_odd`), and the solve of a coarse system, for
//! any kind of field: on the CPU and on a device they are this.

use super::mdwf_even_odd::{coarse_solve, CoarseKrylov, FactorSolve, PvEoParams};
use super::MultigridError;
use crate::fermion::{Dagger, EoForm, EvenOdd, Schur};
use crate::field::linear::Watched;
use crate::solver::{Solver, Stop};
use crate::{fit, ConvertFrom, LinearFn, LinearOp, Parity, Vector, C64};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// A closure as a linear map.
pub struct FnMap<F>(pub F);

impl<V: Vector, F: FnMut(&mut V, &V)> LinearFn<V> for FnMap<F> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        (self.0)(out, inp);
    }
}

/// A coarse operator A = P† D P on coarse fields `C`, with its even-odd form where the coarse
/// lattice has one (`CoarseOp`): D_c = [[A_ee, B_eo], [B_oe, A_oo]], S = A_ee − B_eo A_oo⁻¹ B_oe.
pub trait CoarseOperator<C> {
    /// Whether `schur` and the like are there.
    fn has_even_odd(&self) -> bool;
    /// `out = A inp`.
    fn mult(&self, out: &mut C, inp: &C);
    /// `out = H inp` for H = Γ5 (Γ5 A Γ5) = A Γ5, the Γ5-Hermitian form.
    fn mult_hermitian(&self, out: &mut C, inp: &C);
    /// `v = Γ5 v`.
    fn gamma5(&self, v: &mut C);
    /// `out = S inp` on the even sites; `odd` is scratch.
    fn schur(&self, out: &mut C, inp: &C, odd: &mut C);
    /// `out = g_e − B_eo A_oo⁻¹ g_o`.
    fn schur_source(&self, out: &mut C, g: &C, odd: &mut C);
    /// `c` holds c_e and gets `c_o = A_oo⁻¹ (g_o − B_oe c_e)` added.
    fn schur_solution(&self, c: &mut C, g: &C, odd: &mut C);
    /// `out = inp` on the even sites, zero on the odd ones.
    fn even_part(&self, out: &mut C, inp: &C);
    /// `out = A_ee⁻¹ inp` on the even sites, zero on the odd ones.
    fn even_block_inverse(&self, out: &mut C, inp: &C);
    /// Matrices on the coarse sites of this operator, as `site_blocks` makes them.
    type SiteBlocks;
    /// The coarse sites and the components per site of the fields of this operator.
    fn shape(&self) -> (usize, usize);
    /// A field of `vectors` vectors whose component k at site x of vector v is `value(v, x, k)`.
    fn field_from(
        &self,
        vectors: usize,
        value: &dyn Fn(usize, usize, usize) -> C64,
    ) -> Result<C, MultigridError>;
    /// The components of `c`, `[vector][site][component]`.
    fn values_of(&self, c: &C) -> Result<Vec<C64>, MultigridError>;
    /// The matrices `blocks`, one `dim × dim` row-major matrix for each coarse site.
    fn site_blocks(&self, blocks: Vec<Vec<C64>>) -> Result<Self::SiteBlocks, MultigridError>;
    /// `out = M inp` site by site, for the matrices `blocks`.
    fn apply_site_blocks(&self, out: &mut C, inp: &C, blocks: &Self::SiteBlocks);
}

impl<C, D: CoarseOperator<C>> CoarseOperator<C> for Rc<D> {
    fn has_even_odd(&self) -> bool {
        (**self).has_even_odd()
    }
    fn mult(&self, out: &mut C, inp: &C) {
        (**self).mult(out, inp);
    }
    fn mult_hermitian(&self, out: &mut C, inp: &C) {
        (**self).mult_hermitian(out, inp);
    }
    fn gamma5(&self, v: &mut C) {
        (**self).gamma5(v);
    }
    fn schur(&self, out: &mut C, inp: &C, odd: &mut C) {
        (**self).schur(out, inp, odd);
    }
    fn schur_source(&self, out: &mut C, g: &C, odd: &mut C) {
        (**self).schur_source(out, g, odd);
    }
    fn schur_solution(&self, c: &mut C, g: &C, odd: &mut C) {
        (**self).schur_solution(c, g, odd);
    }
    fn even_part(&self, out: &mut C, inp: &C) {
        (**self).even_part(out, inp);
    }
    fn even_block_inverse(&self, out: &mut C, inp: &C) {
        (**self).even_block_inverse(out, inp);
    }
    type SiteBlocks = D::SiteBlocks;
    fn shape(&self) -> (usize, usize) {
        (**self).shape()
    }
    fn field_from(
        &self,
        vectors: usize,
        value: &dyn Fn(usize, usize, usize) -> C64,
    ) -> Result<C, MultigridError> {
        (**self).field_from(vectors, value)
    }
    fn values_of(&self, c: &C) -> Result<Vec<C64>, MultigridError> {
        (**self).values_of(c)
    }
    fn site_blocks(&self, blocks: Vec<Vec<C64>>) -> Result<Self::SiteBlocks, MultigridError> {
        (**self).site_blocks(blocks)
    }
    fn apply_site_blocks(&self, out: &mut C, inp: &C, blocks: &Self::SiteBlocks) {
        (**self).apply_site_blocks(out, inp, blocks);
    }
}

/// Levels below the coarse lattice, as a map of a coarse field.
pub type Levels<'a, C> = dyn Fn(&mut C, &C) + 'a;

/// `out = A† inp` for the regularized solve of a coarse factor A: by a coarse operator that is
/// A† (a copy), or from the blocks of A themselves.
pub trait ApplyAdjoint<C> {
    fn apply_adjoint(&self, out: &mut C, inp: &C);
}

/// A copy of the adjoint: its `mult`.
impl<C, D: CoarseOperator<C>> ApplyAdjoint<C> for D {
    fn apply_adjoint(&self, out: &mut C, inp: &C) {
        self.mult(out, inp);
    }
}

/// The adjoint of a coarse factor, for its regularized solve.
pub type Adjoint<'a, C> = Box<dyn ApplyAdjoint<C> + 'a>;

/// One coarse solve for the log.
pub(crate) struct CoarseSolveSteps {
    /// "D" or "PV".
    pub factor: &'static str,
    pub solver: &'static str,
    /// The steps with |r|²/|b|² of the vectors, of the system the solver works on.
    pub steps: Vec<(usize, Vec<f64>)>,
}

/// The steps of the coarse solves since they were last taken; kept only once `record` is called.
#[derive(Default)]
pub(crate) struct CoarseSteps {
    on: Cell<bool>,
    solves: RefCell<Vec<CoarseSolveSteps>>,
}

impl CoarseSteps {
    pub(crate) fn record(&self) {
        self.on.set(true);
    }

    pub(crate) fn take(&self) -> Vec<CoarseSolveSteps> {
        self.solves.take()
    }

    /// `a` for one solve whose steps are kept.
    pub(crate) fn watch<'w, A: ?Sized>(
        &'w self,
        factor: &'static str,
        solver: &'static str,
        a: &'w mut A,
    ) -> Watched<'w, A, impl FnMut(usize, &[f64]) + 'w> {
        if self.on.get() {
            self.solves.borrow_mut().push(CoarseSolveSteps {
                factor,
                solver,
                steps: Vec::new(),
            });
        }
        let step = move |iteration: usize, relative: &[f64]| {
            if !self.on.get() {
                return;
            }
            if let Some(solve) = self.solves.borrow_mut().last_mut() {
                solve.steps.push((iteration, relative.to_vec()));
            }
        };
        Watched { a, step }
    }
}

/// A solver of a coarse system, as `solve_shared` calls it: operator, preconditioner, solution
/// (zero on entry), right-hand side.
pub type CoarseSolve<'a, C> =
    dyn FnMut(&mut dyn LinearFn<C>, Option<&mut dyn LinearFn<C>>, &mut C, &C) + 'a;

/// x = (A†A + ε)⁻¹ A† g by CG on all coarse sites, from x = 0: against A⁻¹ g, the component along
/// a right singular vector of A is multiplied by σ²/(σ² + ε). `adj` applies A†; `n` counts the
/// applications of either.
#[allow(clippy::too_many_arguments)]
fn regularized_solve<C: Vector, D: CoarseOperator<C> + ?Sized>(
    (steps, factor): (&CoarseSteps, &'static str),
    a: &D,
    adj: &dyn ApplyAdjoint<C>,
    eps: f64,
    stop: Stop,
    n: &Cell<usize>,
    x: &mut C,
    g: &C,
) {
    let nv = g.num_vectors();
    let mut b = g.zeros_like();
    adj.apply_adjoint(&mut b, g);
    n.set(n.get() + nv);
    // CG drops the vectors that have converged, so `t` and the shift follow `inp`.
    let mut t = g.zeros_like();
    let mut normal = FnMap(|out: &mut C, inp: &C| {
        fit(&mut t, inp);
        a.mult(&mut t, inp);
        adj.apply_adjoint(out, &t);
        n.set(n.get() + 2 * inp.num_vectors());
        out.axpy(&vec![C64::new(eps, 0.0); inp.num_vectors()], inp);
    });
    let mut watched = steps.watch(factor, "CG on A^dag A + eps", &mut normal);
    let _ = crate::solver::Cg::inner(stop).solve(&mut watched, None, x, &b);
}

/// c = A⁻¹ g approximately for the coarse operator `a`, by `solve`: on the even coarse sites
/// where `a` has the even-odd form (preconditioned by the inverses of the blocks there, or
/// with `levels` by the even sites of their cycle), otherwise on all of them, right-
/// preconditioned by `blocks` (the inverses of the blocks) and the levels as far as there are
/// any: z₁ = L r, z = z₁ + B⁻¹ (r − A z₁), one more application of A; an additive combination
/// made BiCGStab worse. `n` counts the applications of `a`.
pub fn solve_shared<C: Vector, D: CoarseOperator<C> + ?Sized>(
    a: &D,
    mut blocks: Option<&mut dyn LinearFn<C>>,
    levels: Option<&Levels<'_, C>>,
    n: &Cell<usize>,
    solve: &mut CoarseSolve<'_, C>,
    c: &mut C,
    g: &C,
) {
    let plain = blocks.is_none() && levels.is_none();
    let mut levels_and_blocks = |out: &mut C, inp: &C| {
        let Some(levels) = levels else {
            match blocks.as_mut() {
                Some(b) => b.mult(out, inp),
                None => out.copy_from(inp),
            }
            return;
        };
        let nv = inp.num_vectors();
        let mut z1 = inp.zeros_like();
        levels(&mut z1, inp);
        let mut r = inp.zeros_like();
        a.mult(&mut r, &z1);
        n.set(n.get() + nv);
        r.aypx(&vec![C64::new(-1.0, 0.0); nv], inp);
        match blocks.as_mut() {
            Some(b) => b.mult(out, &r),
            None => out.copy_from(&r),
        }
        out.axpy(&vec![C64::new(1.0, 0.0); nv], &z1);
    };
    if !a.has_even_odd() {
        let mut whole = FnMap(|out: &mut C, inp: &C| {
            n.set(n.get() + inp.num_vectors());
            a.mult(out, inp);
        });
        if plain {
            return solve(&mut whole, None, c, g);
        }
        return solve(&mut whole, Some(&mut FnMap(levels_and_blocks)), c, g);
    }
    let (mut source, mut odd) = (g.zeros_like(), g.zeros_like());
    a.schur_source(&mut source, g, &mut odd);
    let mut scratch = g.zeros_like();
    let mut schur = FnMap(|out: &mut C, inp: &C| {
        n.set(n.get() + inp.num_vectors());
        a.schur(out, inp, &mut scratch);
    });
    match levels {
        None => {
            let mut m = FnMap(|out: &mut C, inp: &C| a.even_block_inverse(out, inp));
            solve(&mut schur, Some(&mut m), c, &source);
        }
        // The block of A⁻¹ on the even sites is the inverse of the Schur complement: the even
        // sites of what approximates A⁻¹, applied to a field that is zero on the odd sites.
        Some(_) => {
            let mut whole = g.zeros_like();
            let mut m = FnMap(|out: &mut C, inp: &C| {
                fit(&mut whole, inp);
                levels_and_blocks(&mut whole, inp);
                a.even_part(out, &whole);
            });
            solve(&mut schur, Some(&mut m), c, &source);
        }
    }
    a.schur_solution(c, g, &mut odd);
    // The source and the odd sites of the solution: one application's work.
    n.set(n.get() + g.num_vectors());
}

/// P between fine fields `V` on the even sites and coarse fields `G`.
pub trait Transfer<V, G> {
    /// A zero field on the coarse lattice.
    fn coarse_field(&self, vectors: usize) -> G;
    /// `coarse = P† J fine`, J putting the even sites onto the whole lattice.
    fn restrict(&self, coarse: &mut G, fine: &V);
    /// `fine = J† P coarse`, J† taking the even sites.
    fn prolong(&self, fine: &mut V, coarse: &G);
    /// A zero coarse field of the Pauli-Villars factor: on P_v of a split basis, else on P.
    fn pv_coarse_field(&self, vectors: usize) -> G {
        self.coarse_field(vectors)
    }
    /// `coarse = P_v† J fine`, the restriction of the Pauli-Villars factor (P_v = P unless the
    /// basis is split).
    fn restrict_pv(&self, coarse: &mut G, fine: &V) {
        self.restrict(coarse, fine)
    }
    /// `fine = J† P_v coarse`, the prolongation of the Pauli-Villars factor.
    fn prolong_pv(&self, fine: &mut V, coarse: &G) {
        self.prolong(fine, coarse)
    }
    /// Whether the basis is split (`BasisKind::Split`): P_q, made of the B s, for the quark
    /// factor and P_v for the Pauli-Villars one.
    fn is_split(&self) -> bool {
        false
    }
    /// Whether the quark factor is coarsened as D_B.
    fn coarsens_d_b(&self) -> bool {
        self.is_split()
    }
}

/// A P shared by several corrections (the cycles of Ã and Ã† in HMC).
impl<V, G, T: Transfer<V, G>> Transfer<V, G> for std::rc::Rc<T> {
    fn coarse_field(&self, vectors: usize) -> G {
        (**self).coarse_field(vectors)
    }
    fn restrict(&self, coarse: &mut G, fine: &V) {
        (**self).restrict(coarse, fine)
    }
    fn prolong(&self, fine: &mut V, coarse: &G) {
        (**self).prolong(fine, coarse)
    }
    fn pv_coarse_field(&self, vectors: usize) -> G {
        (**self).pv_coarse_field(vectors)
    }
    fn restrict_pv(&self, coarse: &mut G, fine: &V) {
        (**self).restrict_pv(coarse, fine)
    }
    fn prolong_pv(&self, fine: &mut V, coarse: &G) {
        (**self).prolong_pv(fine, coarse)
    }
    fn is_split(&self) -> bool {
        (**self).is_split()
    }
    fn coarsens_d_b(&self) -> bool {
        (**self).coarsens_d_b()
    }
}

/// u = A⁻¹ g approximately for a coarse operator `a` that is nearly its own Γ5-adjoint
/// (A† ≈ Γ5 A Γ5, the Pauli-Villars operator), by MINRES on the Hermitian form H = A Γ5,
/// u = Γ5 w for H w = g: on the even coarse sites where `a` has the even-odd form (the Schur
/// complement of H is S Γ5), else on the whole coarse lattice. `blocks` = |H_xx|⁻¹; with
/// `levels` (Hermitian positive) the even sites of blocks plus levels on the whole coarse
/// lattice. `n` counts the applications of `a`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn minres_on_hermitian<C: Vector, D: CoarseOperator<C> + ?Sized>(
    log: (&CoarseSteps, &'static str),
    a: &D,
    blocks: &mut dyn LinearFn<C>,
    levels: Option<&Levels<'_, C>>,
    n: &Cell<usize>,
    stop: Stop,
    u: &mut C,
    g: &C,
) {
    let nv = g.num_vectors();
    let mut blocks = FnMap(|out: &mut C, inp: &C| {
        blocks.mult(out, inp);
        if let Some(levels) = levels {
            levels(out, inp);
        }
    });
    if a.has_even_odd() {
        // The blocks |H_xx|⁻¹ act within a site and keep a field on the even sites there.
        let (mut source, mut odd) = (g.zeros_like(), g.zeros_like());
        a.schur_source(&mut source, g, &mut odd);
        let (mut turned, mut scratch) = (g.zeros_like(), g.zeros_like());
        let mut h = FnMap(|out: &mut C, inp: &C| {
            n.set(n.get() + inp.num_vectors());
            fit(&mut turned, inp);
            turned.copy_from(inp);
            a.gamma5(&mut turned);
            a.schur(out, &turned, &mut scratch);
        });
        let mut whole = g.zeros_like();
        let mut m = FnMap(|out: &mut C, inp: &C| match levels {
            None => blocks.mult(out, inp),
            Some(_) => {
                fit(&mut whole, inp);
                blocks.mult(&mut whole, inp);
                a.even_part(out, &whole);
            }
        });
        coarse_solve(
            log,
            CoarseKrylov::Minres,
            stop,
            &mut h,
            Some(&mut m),
            u,
            &source,
        );
        a.gamma5(u);
        a.schur_solution(u, g, &mut odd);
        // The source and the odd sites of the solution: one application's work.
        n.set(n.get() + nv);
    } else {
        let mut h = FnMap(|out: &mut C, inp: &C| {
            n.set(n.get() + inp.num_vectors());
            a.mult_hermitian(out, inp);
        });
        coarse_solve(
            log,
            CoarseKrylov::Minres,
            stop,
            &mut h,
            Some(&mut blocks),
            u,
            g,
        );
        a.gamma5(u);
    }
}

/// A domain-wall operator as the correction needs it: the even-odd blocks, and Neff's Q.
pub trait NeffQ<V>: EvenOdd<V> {
    /// `out = Q inp`, or `Q⁻¹ inp`.
    fn mult_q(&self, out: &mut V, inp: &V, inverse: bool);
    /// `out = B⁻¹ inp` with B = b − cY, site-local: on a split basis the quark factor is
    /// coarsened as P_q† D B⁻¹ P_q, so its correction ends with B⁻¹.
    fn mult_b_inverse(&self, out: &mut V, inp: &V);
    /// The parameters its site-local factors depend on: L_s, M5, m, b, c and Neff's α.
    fn site_parameters(&self) -> [f64; 6];
}

/// What the coarse matrix M_c of a correction depends on besides P: the form and the
/// site-local parameters of the two outer operators (their bits).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct MiddleKey {
    form: EoForm,
    outer: [u64; 12],
}

/// The coarse matrices M_c made for one P, one for each key: the cycles of other links and of
/// the other outer operators of the same parts reuse them (M_c holds no links).
pub(crate) type MiddleCache<B> = Rc<RefCell<Vec<(MiddleKey, Rc<B>)>>>;

/// The k lowest right singular vectors V of the quark coarse operator and their singular values, shared by the corrections of
/// the same parts and made at the first correction (`Correction::use_least_squares`).
pub(crate) type LowDirections<C> = Rc<RefCell<Option<Rc<(C, Vec<f64>)>>>>;

/// The least squares after the quark coarse solve: c ← c + V a with the a that minimizes |q − S J† P (c + V a)|
/// on the even sites, S the Schur complement of D and q what the solve of its system aims at. The
/// coarse solve alone minimizes nothing on the fine lattice, so an error of c along a low
/// direction of the coarse operator can be much larger than the part of q it stands for.
struct LeastSquares<V, C> {
    directions: LowDirections<C>,
    /// The shape of the fields on the odd sites, released: `Schur` makes its work fields when it
    /// is applied.
    odd: V,
    /// (W†W)⁻¹ for W = S J† P V, k × k by rows, on the links of this correction; with a threshold
    /// (`LeastSquaresParams::minimum_ratio`) on the directions above it.
    inverse: Option<Vec<C64>>,
}

/// How many columns of M_c a probe of `Correction::use_middle` makes at once: each needs a
/// field on the even sites and its coarse fields.
const MIDDLE_BATCH: usize = 8;

/// e = O_L J† P (P†DP)⁻¹ P† J M J† P (P†D_PV†P)⁻¹ P† J O_R r, the coarse correction for the
/// operator `PvEvenOdd` of `outer` in the form `form` (the top of `mdwf_even_odd`):
///
/// - fine fields `V` on the even sites, with the operators `O`: `plain` = (D, the second
///   factor), which the coarse operators are those of, and `outer`, the same as they are in
///   the operator that is solved (with Neff's α);
/// - P, `T`, into coarse fields `G`; the coarse systems are solved on fields `C`, which may
///   be of a lower precision;
/// - the coarse operators `D`, the quark factor by `params.d_solver` (`solve_shared`), the
///   second by MINRES on H = Γ5 (P†D_PV P)† with `blocks_pv` = |H_xx|⁻¹, on the even coarse
///   sites where there is the even-odd form; or, with another solver, the second coarse
///   operator is the exact adjoint P†D_PV†P itself (`CoarseOp::adjoint`), solved as the first
///   (`solve_shared`, on the even coarse sites where it has the even-odd form) with
///   `blocks_pv` the inverses of its blocks;
/// - a factor solved by `FactorSolve::Regularized` applies its adjoint as well (`adjoints`:
///   (P†DP)† for the first, P†D_PV P for the second), however it is applied;
/// - levels below the coarse lattice for either factor, if they are set.
pub struct Correction<'a, V, G, C, O: NeffQ<V>, T, D: CoarseOperator<C>> {
    plain: (&'a O, &'a O),
    outer: (&'a O, &'a O),
    form: EoForm,
    transfer: T,
    coarse_d: D,
    coarse_pv: D,
    blocks_d: Box<dyn LinearFn<C> + 'a>,
    blocks_pv: Box<dyn LinearFn<C> + 'a>,
    levels_d: Option<Box<Levels<'a, C>>>,
    levels_pv: Option<Box<Levels<'a, C>>>,
    /// The adjoints of the coarse factors solved by `FactorSolve::Regularized`.
    coarse_d_adj: Option<Adjoint<'a, C>>,
    coarse_pv_adj: Option<Adjoint<'a, C>>,
    params: PvEoParams,
    work: (O::Work, O::Work),
    // The fields of the steps of `correct`, named as in its comments (the multigrid note, Eq. (3.14)).
    // `G` is a coarse field in the precision of P, `C` one in that of the coarse solves.
    /// h = O_R r on the even sites, later J† P c before O_L.
    h: V,
    /// A coarse field of the quark step in the precision of P: c before it is prolonged.
    g: G,
    /// The right-hand side of the quark solve, M_c w.
    gc: C,
    /// w = (P†D_PV†P)⁻¹ P_v† J h, the solution of the Pauli-Villars solve.
    w: C,
    /// c = (P†DP)⁻¹ M_c w, the solution of the quark solve.
    c: C,
    /// P_v† J h in the precision of P, of the dimension of P_v (that of P on a shared basis).
    g_pv: G,
    /// The same in the precision of the coarse solves, the right-hand side of the
    /// Pauli-Villars solve.
    gc_pv: C,
    coarse_applications: Cell<usize>,
    steps: Rc<CoarseSteps>,
    /// M_c = P_q† J O_M J† P_v, the factors between the two coarse solves as one matrix on
    /// each coarse site (`use_middle`); without it they are applied on the fine lattice.
    middle: Option<Rc<D::SiteBlocks>>,
    /// The least squares after the quark solve, with `params.least_squares.directions` > 0.
    least_squares: Option<LeastSquares<V, C>>,
    /// Diagnosis: W and the orthonormal U = D_c W, taken out of the quark solve.
    pub(crate) dropped: Option<(C, C)>,
    /// Diagnosis (`diag::exact_factors`): a field on the odd sites for its shape, and J† D_PV^-† J h
    /// or its coarse approximation after O_M, the source of the quark factor.
    pub(crate) exact: Option<(V, V)>,
}

/// Diagnosis: `out` = S⁻¹ b or S^-† b on the even sites of `op`, by CG on S†S.
fn exact_half<V: Vector, O: NeffQ<V>>(
    op: &O,
    odd: &V,
    out: &mut V,
    b: &V,
    dagger: bool,
    stop: Stop,
) {
    let mut schur = Schur::new(op, Parity::Even, &released(b), odd);
    let mut source = b.zeros_like();
    match dagger {
        true => source.copy_from(b),
        false => schur.mult_dag(&mut source, b),
    }
    let mut y = b.zeros_like();
    let mut t = b.zeros_like();
    let mut steps = 0usize;
    let mut normal = FnMap(|to: &mut V, from: &V| {
        fit(&mut t, from);
        schur.mult(&mut t, from);
        schur.mult_dag(to, &t);
        steps += 1;
    });
    let _ = crate::solver::Cg::inner(stop).solve(&mut normal, None, &mut y, &source);
    match dagger {
        true => schur.mult(out, &y),
        false => out.copy_from(&y),
    }
    let mut left = b.zeros_like();
    match dagger {
        true => schur.mult_dag(&mut left, out),
        false => schur.mult(&mut left, out),
    }
    left.axpy(&vec![C64::new(-1.0, 0.0); b.num_vectors()], b);
    let norm = |v: &V| {
        let mut x = vec![0.0; v.num_vectors()];
        v.norm_sqr(&mut x);
        x[0]
    };
    println!(
        "exact {}: {steps} steps, |r|^2/|b|^2 {:.1e}",
        if dagger { "pv" } else { "quark" },
        norm(&left) / norm(b)
    );
}

impl<'a, V, G, C, O, T, D> Correction<'a, V, G, C, O, T, D>
where
    V: Vector,
    G: Vector + ConvertFrom<C>,
    C: Vector + ConvertFrom<G>,
    O: NeffQ<V>,
    T: Transfer<V, G>,
    D: CoarseOperator<C>,
{
    /// `blocks_d`: the inverses of the blocks of P†DP; `adjoints`: those of the factors solved
    /// by `FactorSolve::Regularized`, exactly those. `like`: a field on the even sites;
    /// `coarse_like`: a coarse field as the coarse systems are solved.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        plain: (&'a O, &'a O),
        outer: (&'a O, &'a O),
        form: EoForm,
        transfer: T,
        (coarse_d, coarse_pv): (D, D),
        (blocks_d, blocks_pv): (Box<dyn LinearFn<C> + 'a>, Box<dyn LinearFn<C> + 'a>),
        (coarse_d_adj, coarse_pv_adj): (Option<Adjoint<'a, C>>, Option<Adjoint<'a, C>>),
        params: PvEoParams,
        like: &V,
        coarse_like: &C,
    ) -> Self {
        assert!(
            params.d_solver != CoarseKrylov::Minres,
            "MINRES needs a Hermitian operator: not for the quark factor"
        );
        for (name, solve, adjoint) in [
            ("first", params.d_solver, coarse_d_adj.is_some()),
            ("second", params.pv_solver, coarse_pv_adj.is_some()),
        ] {
            assert_eq!(
                solve.regularized().is_some(),
                adjoint,
                "the {name} coarse factor: its adjoint goes with the regularized solve, and only with it"
            );
        }
        let g_pv = transfer.pv_coarse_field(1);
        Self {
            g_pv,
            gc_pv: coarse_like.zeros_with(1),
            work: (plain.0.even_odd_work(), outer.0.even_odd_work()),
            plain,
            outer,
            form,
            g: transfer.coarse_field(1),
            transfer,
            coarse_d,
            coarse_pv,
            blocks_d,
            blocks_pv,
            levels_d: None,
            levels_pv: None,
            coarse_d_adj,
            coarse_pv_adj,
            params,
            h: like.zeros_with(1),
            gc: coarse_like.zeros_with(1),
            w: coarse_like.zeros_with(1),
            c: coarse_like.zeros_with(1),
            coarse_applications: Cell::new(0),
            steps: Default::default(),
            middle: None,
            least_squares: None,
            dropped: None,
            exact: None,
        }
    }

    /// The least squares after the quark solve (`LeastSquares`), if `params` ask for them, with
    /// the directions `directions`, which the first correction makes if they are not there. `odd`: a
    /// field on the odd sites.
    pub(crate) fn use_least_squares(&mut self, directions: &LowDirections<C>, odd: V) {
        if self.params.least_squares.directions == 0 {
            return;
        }
        assert!(
            !self.transfer.is_split(),
            "the least squares are for the shared basis"
        );
        self.least_squares = Some(LeastSquares {
            directions: directions.clone(),
            odd: released(&odd),
            inverse: None,
        });
    }

    /// V and (W†W)⁻¹ of the least squares, where they are not there yet.
    fn prepare_least_squares(&mut self) {
        let Some(least_squares) = &self.least_squares else {
            return;
        };
        if least_squares.inverse.is_some() {
            return;
        }
        let start = std::time::Instant::now();
        let slot = least_squares.directions.clone();
        let odd = released(&least_squares.odd);
        let found = slot.borrow().clone();
        let v = match found {
            Some(v) => v,
            None => {
                let v = Rc::new(self.low_directions());
                *slot.borrow_mut() = Some(v.clone());
                v
            }
        };
        let (v, sigma) = &*v;
        let k = v.num_vectors();
        let made = start.elapsed().as_secs_f64();
        let mut schur = Schur::new(self.plain.0, Parity::Even, &released(&self.h), &odd);
        let (mut x, mut y) = (self.h.zeros_with(1), self.h.zeros_with(1));
        let mut g = self.transfer.coarse_field(1);
        let mut s = self.gc.zeros_with(1);
        // Column j of W†W = V† P† J S† S J† P V.
        let mut gram = vec![C64::ZERO; k * k];
        for j in 0..k {
            g.convert_from(&v.select(&[j]));
            self.transfer.prolong(&mut x, &g);
            schur.mult(&mut y, &x);
            schur.mult_dag(&mut x, &y);
            self.transfer.restrict(&mut g, &x);
            s.convert_from(&g);
            for (i, z) in dots_with(v, &s, 0).into_iter().enumerate() {
                gram[i * k + j] = z;
            }
        }
        if let Some(least_squares) = &mut self.least_squares {
            let settings = self.params.least_squares;
            // |D_c y| or |y| in the denominator of what the directions are chosen by.
            least_squares.inverse = Some(match settings.minimum_image > 0.0 {
                true => inverse_above(&vec![1.0; k], &gram, settings.minimum_image),
                false => inverse_above(sigma, &gram, settings.minimum_ratio),
            });
        }
        eprintln!(
            "least squares on {k} directions: V {made:.2} s, W†W {:.2} s",
            start.elapsed().as_secs_f64() - made
        );
    }

    /// The k lowest right singular vectors of the quark coarse operator, from 2k random vectors.
    fn low_directions(&mut self) -> (C, Vec<f64>) {
        let settings = self.params.least_squares;
        let (sites, dim) = self.coarse_d.shape();
        let k = settings.directions.min(sites * dim);
        let m = (2 * k).min(sites * dim);
        let start = mr_start(sites * dim, m);
        let x = self
            .coarse_d
            .field_from(m, &|v, x, i| start[(v * sites + x) * dim + i])
            .expect("the start of the low directions");
        let (v, _, sigma, applications) =
            self.quark_low_singular(x, k, settings.rounds, settings.tolerance_sqr, None);
        eprintln!(
            "least squares: {} rounds to {:.0e}, {applications} coarse applications, sigma {:.3e} .. {:.3e}",
            settings.rounds,
            settings.tolerance_sqr,
            sigma[0],
            sigma[k - 1]
        );
        (v, sigma)
    }

    /// c ← c + V a (`LeastSquares`), from the solutions w and c of the two coarse solves; `h` and
    /// `e` are scratch on the even sites.
    fn apply_least_squares(&mut self, e: &mut V) {
        let Some(least_squares) = &self.least_squares else {
            return;
        };
        let v = least_squares.directions.borrow().clone();
        let (Some(v), Some(inverse)) = (v, &least_squares.inverse) else {
            unreachable!("prepared at the start of the correction");
        };
        let v = &v.0;
        let (k, nv) = (v.num_vectors(), self.c.num_vectors());
        // h = q = O_M J† P w, as in `middle_fine` before its restriction.
        self.g_pv.convert_from(&self.w);
        self.transfer.prolong_pv(&mut self.h, &self.g_pv);
        if self.form == EoForm::Left {
            let work = &mut self.work.1;
            self.outer
                .1
                .diag(work, e, &self.h, Parity::Even, Dagger::Yes);
            self.outer
                .0
                .diag(work, &mut self.h, e, Parity::Even, Dagger::No);
        }
        // h = ρ = q − S J† P c.
        let mut schur = Schur::new(
            self.plain.0,
            Parity::Even,
            &released(&self.h),
            &least_squares.odd,
        );
        let mut x = self.h.zeros_like();
        self.g.convert_from(&self.c);
        self.transfer.prolong(&mut x, &self.g);
        schur.mult(e, &x);
        self.h.axpy(&vec![C64::new(-1.0, 0.0); nv], e);
        // a = (W†W)⁻¹ W† ρ.
        schur.mult_dag(&mut x, &self.h);
        self.transfer.restrict(&mut self.g, &x);
        self.gc.convert_from(&self.g);
        let right: Vec<Vec<C64>> = (0..nv).map(|n| dots_with(v, &self.gc, n)).collect();
        for i in 0..k {
            let a: Vec<C64> = right
                .iter()
                .map(|b| {
                    let row = &inverse[i * k..(i + 1) * k];
                    row.iter().zip(b).fold(C64::ZERO, |s, (m, z)| s + *m * *z)
                })
                .collect();
            self.c.axpy(&a, &v.select(&vec![i; nv]));
        }
    }

    /// From now on the factors between the two coarse solves are M_c = P_q† J O_M J† P_v, one
    /// matrix on each coarse site, taken from `cache` or made by `probe_middle` and put there.
    /// `params.middle_on_fine` keeps them on the fine lattice (prolong, O_M, restrict).
    pub(crate) fn use_middle(
        &mut self,
        cache: &MiddleCache<D::SiteBlocks>,
    ) -> Result<(), MultigridError> {
        // With the t̂ lifts in P_q alone the two coarse spaces differ in size and M_c is not square.
        if self.params.middle_on_fine
            || crate::diag::middle_on_fine()
            || (crate::diag::both().is_none()
                && crate::diag::quark_basis().0 != crate::diag::pv_holds_s())
        {
            self.middle = None;
            return Ok(());
        }
        let mut outer = [0; 12];
        let both = [
            self.outer.0.site_parameters(),
            self.outer.1.site_parameters(),
        ];
        for (bits, x) in outer.iter_mut().zip(both.iter().flatten()) {
            *bits = x.to_bits();
        }
        let key = MiddleKey {
            form: self.form,
            outer,
        };
        let found = cache
            .borrow()
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, m)| m.clone());
        let m = match found {
            Some(m) => m,
            None => {
                let m = Rc::new(self.probe_middle()?);
                cache.borrow_mut().push((key, m.clone()));
                m
            }
        };
        self.middle = Some(m);
        Ok(())
    }

    /// M_c by probing: the middle factors applied to the coarse fields e_l (1 in component l
    /// on every coarse site, 0 elsewhere) give column l of the matrix of every coarse site at
    /// once, since the factors act within a coarse site (Sec. III.A.5 of the MG note).
    fn probe_middle(&mut self) -> Result<D::SiteBlocks, MultigridError> {
        let (sites, dim) = self.coarse_d.shape();
        assert_eq!(
            self.coarse_pv.shape(),
            (sites, dim),
            "M_c is square: P_q and P_v of the same size"
        );
        let mut blocks = vec![vec![C64::ZERO; dim * dim]; sites];
        for first in (0..dim).step_by(MIDDLE_BATCH) {
            let m = MIDDLE_BATCH.min(dim - first);
            let one = |v: usize, _x: usize, k: usize| match k == first + v {
                true => C64::new(1.0, 0.0),
                false => C64::ZERO,
            };
            let unit = self.coarse_pv.field_from(m, &one)?;
            let mut out = self.gc.zeros_with(m);
            let (mut h, mut e) = (self.h.zeros_with(m), self.h.zeros_with(m));
            let mut g = self.transfer.coarse_field(m);
            let mut g_pv = self.transfer.pv_coarse_field(m);
            middle_fine(
                &self.transfer,
                (self.outer.0, self.outer.1),
                self.form,
                &mut self.work.1,
                (&mut h, &mut e),
                (&mut g, &mut g_pv),
                &mut out,
                &unit,
            );
            let values = self.coarse_d.values_of(&out)?;
            for v in 0..m {
                for (x, block) in blocks.iter_mut().enumerate() {
                    for i in 0..dim {
                        block[i * dim + first + v] = values[(v * sites + x) * dim + i];
                    }
                }
            }
        }
        if crate::diag::middle_through_t() {
            for (x, block) in blocks.iter_mut().enumerate() {
                crate::diag::through_t(block, x, dim);
            }
            println!("  middle factor through the t̂ alone");
        }
        self.coarse_d.site_blocks(blocks)
    }

    /// For the low directions: c = D_c⁻¹ g for the quark coarse operator, by the solver of the cycle
    /// (its preconditioners and levels) to |r|²/|b|² < `tolerance_sqr`.
    pub(crate) fn solve_quark_coarse(&mut self, c: &mut C, g: &C, tolerance_sqr: f64, max: usize) {
        let stop = Stop::simple(tolerance_sqr, max);
        let d_solver = self
            .params
            .d_solver
            .krylov()
            .expect("a Krylov solver for the quark factor");
        c.set_zero();
        solve_shared(
            &self.coarse_d,
            Some(&mut *self.blocks_d),
            self.levels_d.as_deref(),
            &self.coarse_applications,
            &mut |a, m, x, b| coarse_solve((&self.steps, "D"), d_solver, stop, a, m, x, b),
            c,
            g,
        );
    }

    /// For the least squares and RUTTICE_GHOST_DIAG=k: the k smallest singular triplets D_c v_j = σ_j u_j of
    /// the quark coarse operator, by subspace iteration with D_c⁻¹ on the 2k vectors `x` (`iters`
    /// rounds, each a solve of the cycle's coarse solver to |r|²/|b|² < `tol`, then
    /// Gram–Schmidt), and the Rayleigh–Ritz step for D_c†D_c on their span. Returns V, U (D_c V
    /// made orthonormal), the σ_j and the coarse-operator applications it took.
    pub(crate) fn quark_low_singular(
        &mut self,
        mut x: C,
        k: usize,
        iters: usize,
        tol: f64,
        mut adjoint: Option<(&D, Box<dyn LinearFn<C> + '_>)>,
    ) -> (C, C, Vec<f64>, usize) {
        let m = x.num_vectors();
        assert!(m >= k);
        let n0 = self.coarse_applications();
        orthonormalize(&mut x);
        for _ in 0..iters {
            let mut y = x.zeros_like();
            // (D_c†D_c)⁻¹ = D_c⁻¹ D_c†⁻¹ has the singular vectors of the smallest σ on top; D_c⁻¹
            // alone goes to the lowest eigenvectors, others where D_c is not normal.
            if let Some((adjoint, blocks)) = adjoint.as_mut() {
                let mut t = x.zeros_like();
                solve_shared(
                    *adjoint,
                    Some(&mut **blocks),
                    None,
                    &self.coarse_applications,
                    &mut |a, m, x, b| {
                        let stop = Stop::simple(tol, 5000);
                        let solver = CoarseKrylov::BiCgStab;
                        coarse_solve((&self.steps, "D"), solver, stop, a, m, x, b)
                    },
                    &mut t,
                    &x,
                );
                let mut check = x.zeros_like();
                adjoint.mult(&mut check, &t);
                check.axpy(&vec![C64::new(-1.0, 0.0); m], &x);
                let mut left = vec![0.0; m];
                check.norm_sqr(&mut left);
                println!(
                    "mr: |D_c† y - x|^2 at most {:.1e}",
                    left.iter().fold(0.0f64, |a, b| a.max(*b))
                );
                x = t;
            }
            self.solve_quark_coarse(&mut y, &x, tol, 5000);
            orthonormalize(&mut y);
            x = y;
        }
        let mut b = x.zeros_like();
        self.coarse_d.mult(&mut b, &x);
        let mut gram = vec![C64::new(0.0, 0.0); m * m];
        for i in 0..m {
            let bi = b.select(&[i]);
            for j in 0..m {
                let mut d = [C64::new(0.0, 0.0)];
                bi.dot(&b.select(&[j]), &mut d);
                gram[i * m + j] = d[0];
            }
        }
        let (lam, w) = crate::numerics::hermitian_eigen(m, &gram);
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| lam[a].total_cmp(&lam[b]));
        let mut v = x.zeros_with(k);
        for (j, &c) in order.iter().take(k).enumerate() {
            let mut vj = x.zeros_with(1);
            for l in 0..m {
                vj.axpy(&[w[l * m + c]], &x.select(&[l]));
            }
            v.assign(&[j], &vj);
        }
        let mut u = v.zeros_like();
        self.coarse_d.mult(&mut u, &v);
        let mut nu = vec![0.0; k];
        u.norm_sqr(&mut nu);
        let sigma: Vec<f64> = nu.iter().map(|x| x.sqrt()).collect();
        orthonormalize(&mut u);
        (v, u, sigma, self.coarse_applications() - n0)
    }

    pub fn params(&self) -> &PvEoParams {
        &self.params
    }

    /// The coarse fields of the Pauli-Villars step like `c` (the dimension of P_v).
    #[cfg(feature = "cuda-bridge")]
    pub(crate) fn set_pv_like(&mut self, c: &C) {
        self.gc_pv = c.zeros_with(1);
        self.w = c.zeros_with(1);
    }

    /// Levels below the coarse lattice for the solves of the quark factor: an approximate
    /// inverse of P†DP on the whole coarse lattice.
    pub(crate) fn set_levels_d(&mut self, levels: Box<Levels<'a, C>>) {
        self.levels_d = Some(levels);
    }

    /// The same for the second factor, solved by MINRES: `levels(out, inp)` adds to `out`
    /// what the levels give of `inp`, Hermitian positive.
    pub(crate) fn set_levels_pv(&mut self, levels: Box<Levels<'a, C>>) {
        assert!(
            self.params.pv_solver == CoarseKrylov::Minres,
            "levels for the second factor go with MINRES"
        );
        self.levels_pv = Some(levels);
    }

    /// For the ghost diagnostic: after `correct`, the quark solution c in the fine precision
    /// (`g`), the same in the coarse precision, P, D and P†DP.
    #[cfg(feature = "cuda-bridge")]
    /// For the ghost diagnostic: the quark operator that the quark factor coarsens.
    pub(crate) fn plain_op(&self) -> &'a O {
        self.plain.0
    }

    #[cfg(feature = "cuda-bridge")]
    pub(crate) fn diag_parts(&self) -> (&G, &C, &T, &O, &D) {
        (
            &self.g,
            &self.c,
            &self.transfer,
            self.plain.0,
            &self.coarse_d,
        )
    }

    /// Diagnosis, after `correct` of one vector: |P_v† h|, |w|, |g|, |c| and |D_c c|.
    #[cfg(feature = "cuda-bridge")]
    pub(crate) fn chain_norms(&self) -> [f64; 5] {
        let norm = |v: &C| {
            let mut x = [0.0];
            v.norm_sqr(&mut x);
            x[0].sqrt()
        };
        let mut image = self.c.zeros_like();
        self.coarse_d.mult(&mut image, &self.c);
        [
            norm(&self.gc_pv),
            norm(&self.w),
            norm(&self.gc),
            norm(&self.c),
            norm(&image),
        ]
    }

    /// The steps of the coarse solves, for the log.
    pub(crate) fn steps(&self) -> &Rc<CoarseSteps> {
        &self.steps
    }

    /// The steps kept in `steps`, shared with other corrections.
    #[cfg(feature = "cuda-bridge")]
    pub(crate) fn share_steps(&mut self, steps: &Rc<CoarseSteps>) {
        self.steps = steps.clone();
    }

    /// Coarse-operator applications so far (both factors, the preconditioners' included).
    pub fn coarse_applications(&self) -> usize {
        self.coarse_applications.get()
    }

    /// `e` = the coarse correction of `r`, fields on the even sites.
    pub fn correct(&mut self, e: &mut V, r: &V) {
        self.prepare_least_squares();
        self.solve_coarse(e, r);
        self.apply_least_squares(e);
        let Self {
            plain: (op, _),
            outer: (op_a, _),
            form,
            transfer,
            work: (work, _),
            h,
            g,
            c,
            exact,
            ..
        } = self;
        if let (true, true, Some((odd, u))) = (
            crate::diag::solving(),
            crate::diag::exact_factors().1,
            exact.as_ref(),
        ) {
            exact_half(*op, odd, h, u, false, Stop::simple(1e-6, 4000));
            match form {
                EoForm::Right => op.diag(work, e, h, Parity::Even, Dagger::No),
                EoForm::Left => op_a.mult_q(e, h, true),
            }
            return;
        }
        // e = O_L J† P c: C_e (right form) or Q_e⁻¹ (left form); on a split basis
        // e = O_L B_e⁻¹ J† P_q c.
        g.convert_from(c);
        transfer.prolong(h, g);
        if transfer.coarsens_d_b() {
            op.mult_b_inverse(e, h);
            h.copy_from(e);
        }
        match form {
            EoForm::Right => op.diag(work, e, h, Parity::Even, Dagger::No),
            EoForm::Left => op_a.mult_q(e, h, true),
        }
    }

    /// The two coarse solves of `correct`: w and c from `r`, with `e` as scratch.
    fn solve_coarse(&mut self, e: &mut V, r: &V) {
        let nv = r.num_vectors();
        let Self {
            plain: (_, pv),
            outer: (op_a, pv_a),
            form,
            transfer,
            coarse_d,
            coarse_pv,
            blocks_d,
            blocks_pv,
            levels_d,
            levels_pv,
            coarse_pv_adj,
            coarse_d_adj,
            params,
            work: (work, work_a),
            h,
            g,
            gc,
            w,
            c,
            g_pv,
            gc_pv,
            coarse_applications: n,
            steps,
            middle,
            least_squares: _,
            dropped,
            exact,
        } = self;
        fit(h, r);
        if g.num_vectors() != nv {
            *g = transfer.coarse_field(nv);
            for f in [&mut *gc, &mut *w, &mut *c, &mut *gc_pv] {
                *f = f.zeros_with(nv);
            }
            *g_pv = g_pv.zeros_with(nv);
        }
        let (even, coarse_pv, n) = (Parity::Even, &*coarse_pv, &*n);
        let stop = Stop::simple(params.coarse_tolerance_sqr, params.coarse_max_iterations);
        let pv_stop = Stop::simple(params.pv_tolerance_sqr, params.pv_max_iterations);

        // h = O_R r, g = P† J h.
        match form {
            EoForm::Right => pv.diag(work, h, r, even, Dagger::Yes),
            EoForm::Left => pv_a.mult_q(h, r, true),
        }
        let exact_pv = exact.is_some() && crate::diag::solving() && crate::diag::exact_factors().0;
        if let (true, Some((odd, u))) = (exact_pv, exact.as_mut()) {
            assert_eq!(nv, 1, "RUTTICE_EXACT takes one right-hand side");
            exact_half(*pv, odd, u, h, true, Stop::simple(1e-10, 1000));
        }
        // The Pauli-Villars step restricts and prolongs with P_v (P unless the basis is split).
        transfer.restrict_pv(g_pv, h);
        gc_pv.convert_from(g_pv);

        // w = (P†D_PV†P)⁻¹ g: by CG on the regularized normal equations of the exact adjoint
        // (`coarse_pv`), by MINRES, w = Γ5 u with P†D_PV P u = Γ5 g (P†D_PV P taken as its own
        // Γ5-adjoint), or by a Krylov solver on the exact adjoint. The last two preconditioned by
        // the blocks, and the levels below if there are any.
        w.set_zero();
        if let (FactorSolve::Regularized { eps }, Some(adj)) = (params.pv_solver, coarse_pv_adj) {
            regularized_solve((steps, "PV"), coarse_pv, &**adj, eps, pv_stop, n, w, gc_pv);
        } else if params.pv_solver == CoarseKrylov::Minres {
            coarse_pv.gamma5(gc_pv);
            minres_on_hermitian(
                (steps, "PV"),
                coarse_pv,
                &mut **blocks_pv,
                levels_pv.as_deref(),
                n,
                pv_stop,
                w,
                gc_pv,
            );
            coarse_pv.gamma5(w);
        } else {
            let pv_solver = params.pv_solver.krylov().expect("a Krylov solver");
            solve_shared(
                coarse_pv,
                Some(&mut **blocks_pv),
                levels_pv.as_deref(),
                n,
                &mut |a, m, x, b| coarse_solve((steps, "PV"), pv_solver, pv_stop, a, m, x, b),
                w,
                gc_pv,
            );
        }

        // g = M_c w, M_c = P_q† J O_M J† P_v on each coarse site (`use_middle`), or the same on
        // the fine lattice.
        match middle.as_deref() {
            Some(m) => coarse_d.apply_site_blocks(gc, w, m),
            None => middle_fine(
                &*transfer,
                (*op_a, *pv_a),
                *form,
                work_a,
                (h, e),
                (g, g_pv),
                gc,
                &*w,
            ),
        }

        if let (true, Some((_, u))) = (crate::diag::solving(), exact.as_mut()) {
            if !exact_pv {
                g_pv.convert_from(w);
                transfer.prolong_pv(u, g_pv);
            }
            // u becomes O_M u, the source of the quark factor, as in `middle_fine`.
            if *form == EoForm::Left {
                pv_a.diag(work_a, e, u, even, Dagger::Yes);
                op_a.diag(work_a, u, e, even, Dagger::No);
            }
            if exact_pv {
                transfer.restrict(g, u);
                gc.convert_from(g);
            }
        }

        // c = D_c⁻¹ (1 − U U†) g has no part along the W with U = D_c W.
        let watch = crate::env::switch("RUTTICE_DROP_WATCH");
        if let (true, Some((_, u))) = (watch, &*dropped) {
            // How much of the source of the quark solve lies along every direction.
            let mut all = [0.0];
            gc.norm_sqr(&mut all);
            let parts: Vec<f64> = (0..u.num_vectors())
                .map(|j| {
                    let mut d = [C64::new(0.0, 0.0)];
                    u.select(&[j]).dot(gc, &mut d);
                    d[0].norm_sqr() / all[0]
                })
                .collect();
            let total: f64 = parts.iter().sum();
            println!(
                "fed: |U† g|/|g| {:.3e} of each {}",
                total.sqrt(),
                parts
                    .iter()
                    .map(|x| format!("{:.1e}", x.sqrt()))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        if let (false, Some((_, u))) = (watch, &*dropped) {
            assert_eq!(nv, 1, "RUTTICE_DROP takes one right-hand side");
            for j in 0..u.num_vectors() {
                let uj = u.select(&[j]);
                let mut d = [C64::new(0.0, 0.0)];
                uj.dot(gc, &mut d);
                gc.axpy(&[-d[0]], &uj);
            }
        }
        // c = (P†DP)⁻¹ g, or regularized as the second factor.
        c.set_zero();
        if let (FactorSolve::Regularized { eps }, Some(adj)) = (params.d_solver, coarse_d_adj) {
            regularized_solve((steps, "D"), &*coarse_d, &**adj, eps, stop, n, c, gc);
        } else {
            let d_solver = params.d_solver.krylov().expect("a Krylov solver");
            solve_shared(
                &*coarse_d,
                Some(&mut **blocks_d),
                levels_d.as_deref(),
                n,
                &mut |a, m, x, b| coarse_solve((steps, "D"), d_solver, stop, a, m, x, b),
                c,
                gc,
            );
        }
        // The solve stops early, and what its residual keeps along U comes back in c as W:
        // c − W U† D_c c has none of it.
        if let (false, Some((w, u))) = (watch, &*dropped) {
            let mut image = c.zeros_like();
            coarse_d.mult(&mut image, c);
            let (mut left, mut all) = (0.0, [0.0]);
            gc.norm_sqr(&mut all);
            for j in 0..u.num_vectors() {
                let mut d = [C64::new(0.0, 0.0)];
                u.select(&[j]).dot(&image, &mut d);
                left += d[0].norm_sqr();
                c.axpy(&[-d[0]], &w.select(&[j]));
            }
            println!(
                "drop: left along U after the solve {:.2e} of |g|",
                (left / all[0]).sqrt()
            );
        }
    }
}

/// `out` = P_q† J O_M J† P_v `inp` on the fine lattice: O_M = 1 (right form) or
/// C_e^(α) C_PV,e^(α)† (left form). `h`, `e` (even sites), `g` (P_q) and `g_pv` (P_v) are scratch
/// of the vectors of `inp`.
#[allow(clippy::too_many_arguments)]
fn middle_fine<V, G, C, O, T>(
    transfer: &T,
    (op_a, pv_a): (&O, &O),
    form: EoForm,
    work_a: &mut O::Work,
    (h, e): (&mut V, &mut V),
    (g, g_pv): (&mut G, &mut G),
    out: &mut C,
    inp: &C,
) where
    V: Vector,
    G: Vector + ConvertFrom<C>,
    C: Vector + ConvertFrom<G>,
    O: NeffQ<V>,
    T: Transfer<V, G>,
{
    g_pv.convert_from(inp);
    transfer.prolong_pv(h, g_pv);
    if form == EoForm::Left {
        pv_a.diag(work_a, e, h, Parity::Even, Dagger::Yes);
        op_a.diag(work_a, h, e, Parity::Even, Dagger::No);
    }
    transfer.restrict(g, h);
    out.convert_from(g);
}

/// A coarse operator of the CPU that its solver and the preconditioner of that share.
impl<T: crate::Storage> CoarseOperator<crate::Field<T, crate::Coarse>>
    for RefCell<super::CoarseOp<T>>
{
    fn has_even_odd(&self) -> bool {
        self.borrow().has_even_odd()
    }
    fn mult(&self, out: &mut crate::Field<T, crate::Coarse>, inp: &crate::Field<T, crate::Coarse>) {
        self.borrow_mut().mult(out, inp);
    }
    fn mult_hermitian(
        &self,
        out: &mut crate::Field<T, crate::Coarse>,
        inp: &crate::Field<T, crate::Coarse>,
    ) {
        use crate::LinearOp;
        self.borrow_mut().mult_dag(out, inp);
        self.borrow().gamma5(out);
    }
    fn gamma5(&self, v: &mut crate::Field<T, crate::Coarse>) {
        self.borrow().gamma5(v);
    }
    fn schur(
        &self,
        out: &mut crate::Field<T, crate::Coarse>,
        inp: &crate::Field<T, crate::Coarse>,
        odd: &mut crate::Field<T, crate::Coarse>,
    ) {
        self.borrow().schur(out, inp, odd);
    }
    fn schur_source(
        &self,
        out: &mut crate::Field<T, crate::Coarse>,
        g: &crate::Field<T, crate::Coarse>,
        odd: &mut crate::Field<T, crate::Coarse>,
    ) {
        self.borrow().schur_source(out, g, odd);
    }
    fn schur_solution(
        &self,
        c: &mut crate::Field<T, crate::Coarse>,
        g: &crate::Field<T, crate::Coarse>,
        odd: &mut crate::Field<T, crate::Coarse>,
    ) {
        self.borrow().schur_solution(c, g, odd);
    }
    fn even_part(
        &self,
        out: &mut crate::Field<T, crate::Coarse>,
        inp: &crate::Field<T, crate::Coarse>,
    ) {
        self.borrow().even_part(out, inp);
    }
    fn even_block_inverse(
        &self,
        out: &mut crate::Field<T, crate::Coarse>,
        inp: &crate::Field<T, crate::Coarse>,
    ) {
        self.borrow().even_block_inverse(out, inp);
    }
    type SiteBlocks = super::BlockMap;
    fn shape(&self) -> (usize, usize) {
        let a = self.borrow();
        (a.lattice().num_sites(), a.dim())
    }
    fn field_from(
        &self,
        vectors: usize,
        value: &dyn Fn(usize, usize, usize) -> C64,
    ) -> Result<crate::Field<T, crate::Coarse>, MultigridError> {
        use crate::kernel::Number;
        let a = self.borrow();
        let dim = a.dim();
        let mut f =
            crate::Field::<T, crate::Coarse>::with_shape(a.lattice(), 2 * dim, 1, vectors, 1);
        for x in 0..a.lattice().num_sites() {
            for (v, part) in f.site_mut(0, x).chunks_exact_mut(2 * dim).enumerate() {
                for k in 0..dim {
                    let z = value(v, x, k);
                    part[2 * k] = T::store(Number::from_f64(z.re));
                    part[2 * k + 1] = T::store(Number::from_f64(z.im));
                }
            }
        }
        Ok(f)
    }
    fn values_of(&self, c: &crate::Field<T, crate::Coarse>) -> Result<Vec<C64>, MultigridError> {
        use crate::kernel::Real;
        let (sites, dim) = self.shape();
        assert!(c.num_sites() == sites && c.internal_dof() == 2 * dim);
        let mut out = vec![C64::ZERO; c.num_vectors() * sites * dim];
        for x in 0..sites {
            for (v, part) in c.site(0, x).chunks_exact(2 * dim).enumerate() {
                for k in 0..dim {
                    out[(v * sites + x) * dim + k] =
                        C64::new(part[2 * k].load().to_f64(), part[2 * k + 1].load().to_f64());
                }
            }
        }
        Ok(out)
    }
    fn site_blocks(&self, blocks: Vec<Vec<C64>>) -> Result<super::BlockMap, MultigridError> {
        Ok(super::BlockMap::from_blocks(self.borrow().dim(), blocks))
    }
    fn apply_site_blocks(
        &self,
        out: &mut crate::Field<T, crate::Coarse>,
        inp: &crate::Field<T, crate::Coarse>,
        blocks: &super::BlockMap,
    ) {
        blocks.apply(out, inp);
    }
}

/// The start of the search of `Correction::quark_low_singular`, `m` vectors of
/// `n` complex numbers one after the other, the same on every backend.
pub(crate) fn mr_start(n: usize, m: usize) -> Vec<C64> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut rnd = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    (0..m * n).map(|_| C64::new(rnd(), rnd())).collect()
}

/// The shape of `like`, one vector that has given its memory back (`Vector::release`).
fn released<V: Vector>(like: &V) -> V {
    let mut x = like.zeros_with(1);
    x.release();
    x
}

/// ⟨v_i | x_n⟩ for every vector i of `v`.
fn dots_with<C: Vector>(v: &C, x: &C, n: usize) -> Vec<C64> {
    let k = v.num_vectors();
    let mut out = vec![C64::ZERO; k];
    v.dot(&x.select(&vec![n; k]), &mut out);
    out
}

/// The inverse of `gram` = W†W, W = S J† P V with D_c V = U Σ, on the directions y of V whose
/// ratio |S J† P y| / |D_c y| is above `minimum`, zero on the others. The y are the
/// eigenvectors of Σ⁻¹ W†W Σ⁻¹, orthogonal in both norms, so the least squares on some of them
/// leave the others alone. With ones for `sigma` the ratio is |S J† P y| / |y|, which is about 1 or
/// more for the images of low modes on the wrong wall and small for true low modes.
fn inverse_above(sigma: &[f64], gram: &[C64], minimum: f64) -> Vec<C64> {
    let k = sigma.len();
    let mut scaled = vec![C64::ZERO; k * k];
    for i in 0..k {
        for j in 0..k {
            scaled[i * k + j] =
                (gram[i * k + j] + gram[j * k + i].conj()).scale(0.5 / (sigma[i] * sigma[j]));
        }
    }
    let (lambda, u) = crate::numerics::hermitian_eigen(k, &scaled);
    let mut out = vec![C64::ZERO; k * k];
    let mut taken = 0;
    for l in (0..k).filter(|&l| lambda[l] > (minimum * minimum).max(f64::MIN_POSITIVE)) {
        taken += 1;
        for i in 0..k {
            for j in 0..k {
                out[i * k + j] += (u[i * k + l] * u[j * k + l].conj())
                    .scale(1.0 / (lambda[l] * sigma[i] * sigma[j]));
            }
        }
    }
    let mut ratios: Vec<f64> = lambda.iter().map(|l| l.max(0.0).sqrt()).collect();
    ratios.sort_by(f64::total_cmp);
    ratios.truncate(64);
    eprintln!("least squares: {taken} of {k} directions above {minimum}, ratios {ratios:.2?}");
    out
}

/// Gram–Schmidt, twice, on the vectors of `x`.
pub(crate) fn orthonormalize<C: Vector>(x: &mut C) {
    for _ in 0..2 {
        for j in 0..x.num_vectors() {
            let mut xj = x.select(&[j]);
            for l in 0..j {
                let xl = x.select(&[l]);
                let mut d = [C64::new(0.0, 0.0)];
                xl.dot(&xj, &mut d);
                xj.axpy(&[C64::new(-d[0].re, -d[0].im)], &xl);
            }
            let mut nn = [0.0];
            xj.norm_sqr(&mut nn);
            xj.scale(&[1.0 / nn[0].sqrt()]);
            x.assign(&[j], &xj);
        }
    }
}
