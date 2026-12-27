//! Two flavors of fermions in HMC: the pseudofermion action S = φ† (D†D)⁻¹ φ and its force,
//! for operators of Wilson type made of (optionally smeared) links.

use super::solve::{chebyshev_cg, converged, stop_for_cg, Pre};
use super::{traceless_antihermitian, Chrono, LinkField, Links, MdAction, Mseries};
use super::{MultigridSetup, NormalSolver, Preconditioner};
use crate::fermion::{Bound, FermionOp, HopTerms, Variant};
use crate::gauge::{link, GaugeSmearing};
use crate::kernel::{ColorMatrix, Cplx, NColor, NColorSpinorReals, NLinkMatrixReals, NSpin};
use crate::solver::{SolveError, SolveInfo, Stop};
use crate::{for_sites, Field, Gauge, Lattice, LinearFn, NDim, Normal, Spinor, Vector, C64};
use std::rc::Rc;
use std::sync::Arc;

/// A spinor field of one vector.
pub(super) type Psi = Field<f64, Spinor>;

/// Σ_spin a(x) b(x)†, a color matrix per site, accumulated into `m` times `k`; with
/// several spinors per site (a fifth dimension), summed over them too.
fn add_outer(m: &mut [f64], a: &Psi, b: &Psi, k: f64) {
    let (sa, sb) = (a.slab(0), b.slab(0));
    let per = sa.len() / (m.len() / NLinkMatrixReals);
    for_sites(m, NLinkMatrixReals, |x, out| {
        let (va, vb) = (&sa[per * x..per * (x + 1)], &sb[per * x..per * (x + 1)]);
        let mut acc = ColorMatrix::from_reals(out);
        for (va, vb) in va
            .as_chunks::<NColorSpinorReals>()
            .0
            .iter()
            .zip(vb.as_chunks::<NColorSpinorReals>().0)
        {
            for spin in 0..NSpin {
                for i in 0..NColor {
                    let ai =
                        Cplx::new(va[2 * (i + NColor * spin)], va[2 * (i + NColor * spin) + 1]);
                    for j in 0..NColor {
                        let bj = Cplx::new(
                            vb[2 * (j + NColor * spin)],
                            -vb[2 * (j + NColor * spin) + 1],
                        );
                        acc.0[i][j] += (ai * bj).scale(k);
                    }
                }
            }
        }
        acc.write_reals(out);
    });
}

/// M_μ(x) of the module documentation for the operator `op` (its links): Re tr X M is the
/// change of S = −2 Re ζ† δD η … per unit of X, i.e. dS for δU = X U.
pub(crate) fn hop_derivative<O: HopTerms<Psi> + ?Sized>(
    op: &O,
    zeta: &Psi,
    eta: &Psi,
) -> Field<f64, Gauge> {
    kernel_derivative(op, op.hop_coefficient(), zeta, eta)
}

/// `hop_derivative` for an operator whose hops are those of the Wilson kernel `op` (γ5 its
/// four-dimensional one) with coefficient `c`, acting on `eta`.
pub(crate) fn kernel_derivative<O: HopTerms<Psi> + ?Sized>(
    op: &O,
    c: f64,
    zeta: &Psi,
    eta: &Psi,
) -> Field<f64, Gauge> {
    let lat = eta.lattice();
    let ls = eta.slab(0).len() / (NColorSpinorReals * lat.num_sites());
    super::count::hop_force(lat.num_sites(), ls);
    // One formula on both backends: γ5 and the neighbor terms here count nothing of their own.
    crate::meter::uncounted(|| {
        let mut work = op.work();
        let mut g5_eta = eta.zeros_like();
        let mut g5_zeta = eta.zeros_like();
        op.mult_gamma5(&mut work, &mut g5_eta, eta);
        op.mult_gamma5(&mut work, &mut g5_zeta, zeta);
        let mut m = Field::<f64, Gauge>::gauge(lat);
        let mut h = eta.zeros_like();
        for mu in 0..NDim {
            h.set_zero();
            op.hop_forward(&mut work, mu, &mut h, eta);
            add_outer(m.slab_mut(mu), &h, zeta, -2.0 * c);
            h.set_zero();
            op.hop_forward(&mut work, mu, &mut h, &g5_zeta);
            add_outer(m.slab_mut(mu), &g5_eta, &h, 2.0 * c);
        }
        m
    })
}

/// The part of M that comes from the clover term −κ c_SW Σ_(μ<ν) F_μν ⊗ γ_μ γ_ν of D, for the links
/// `u` of the operator (F_μν = (Q − Q†)/8, Q the four leaves at x; `clover`'s convention), summed
/// over the pairs (w, ζ, η) with weights w: the insertions of all pairs first, then one leaf walk.
pub(crate) fn clover_derivative(
    u: &Field<f64, Gauge>,
    kappa_csw: f64,
    pairs: &[(f64, &Psi, &Psi)],
) -> Field<f64, Gauge> {
    let mut b = CloverInsertion::new(u.lattice());
    for &(w, zeta, eta) in pairs {
        b.add(w * kappa_csw, zeta, eta);
    }
    b.leaves(u)
}

/// B_μν(x) of `clover_derivative` for the six planes, in two fields of four matrices per
/// site, summed over any number of pairs (ζ, η) before the leaves are walked once.
pub(crate) struct CloverInsertion {
    b: [Field<f64, Gauge>; 2],
}

impl CloverInsertion {
    pub fn new(lat: &std::sync::Arc<crate::Lattice>) -> Self {
        Self {
            b: [
                Field::<f64, Gauge>::gauge(lat),
                Field::<f64, Gauge>::gauge(lat),
            ],
        }
    }

    /// B += κ c_SW (A − A†)/4 with A_μν(x) = Σ_spin γ_μγ_ν η(x) ζ(x)†.
    pub fn add(&mut self, kappa_csw: f64, zeta: &Psi, eta: &Psi) {
        use crate::gauge::PLANES;
        use crate::kernel::{Dirac, GammaRepre};
        super::count::clover_insertion(zeta.lattice().num_sites());
        let (sz, se) = (zeta.slab(0), eta.slab(0));
        for (plane, &(mu, nu)) in PLANES.iter().enumerate() {
            let g = Dirac::GAMMA[mu].mul(&Dirac::GAMMA[nu]);
            for_sites(
                self.b[plane / NDim].slab_mut(plane % NDim),
                NLinkMatrixReals,
                |x, out| {
                    let (z, e) = (
                        &sz[NColorSpinorReals * x..NColorSpinorReals * (x + 1)],
                        &se[NColorSpinorReals * x..NColorSpinorReals * (x + 1)],
                    );
                    let mut a = ColorMatrix::zero();
                    for spin in 0..NSpin {
                        let t = g.col[spin];
                        for i in 0..NColor {
                            let gi = g.val[spin].times(Cplx::new(
                                e[2 * (i + NColor * t)],
                                e[2 * (i + NColor * t) + 1],
                            ));
                            for j in 0..NColor {
                                let zj = Cplx::new(
                                    z[2 * (j + NColor * spin)],
                                    -z[2 * (j + NColor * spin) + 1],
                                );
                                a.0[i][j] += gi * zj;
                            }
                        }
                    }
                    ColorMatrix::from_reals(out)
                        .add(&a.sub(&a.adj()).scale(kappa_csw / 4.0))
                        .write_reals(out);
                },
            );
        }
    }

    /// M of the leaves through each link of `u` with B inserted.
    pub fn leaves(&self, u: &Field<f64, Gauge>) -> Field<f64, Gauge> {
        clover_leaves(u, &self.b)
    }
}

/// The leaf walk of `clover_derivative` for the insertions `b`.
fn clover_leaves(u: &Field<f64, Gauge>, b: &[Field<f64, Gauge>; 2]) -> Field<f64, Gauge> {
    use crate::gauge::paths::{Extended, Step};
    use crate::gauge::PLANES;
    let lat = u.lattice();
    super::count::clover_leaves(lat.num_sites());
    let eu = Extended::new(u, 2);
    // The same depth as the links: the indices are the same.
    let eb = [Extended::new(&b[0], 2), Extended::new(&b[1], 2)];
    let (f, bk) = (true, false);
    let walk = |e: usize, path: &[Step]| -> (ColorMatrix<f64>, usize) {
        let mut m = ColorMatrix::identity();
        let mut y = e;
        for &s in path {
            let (l, z) = eu.step(y, s);
            m = m.mul(&l);
            y = z;
        }
        (m, y)
    };
    let mut m = Field::<f64, Gauge>::gauge(lat);
    for rho in 0..NDim {
        for_sites(m.slab_mut(rho), NLinkMatrixReals, |y, out| {
            let e = eu.at(y);
            let mut acc = ColorMatrix::zero();
            for (plane, &(mu, nu)) in PLANES.iter().enumerate() {
                if rho != mu && rho != nu {
                    continue;
                }
                let leaves: [[Step; 4]; 4] = [
                    [(mu, f), (nu, f), (mu, bk), (nu, bk)],
                    [(nu, f), (mu, bk), (nu, bk), (mu, f)],
                    [(mu, bk), (nu, bk), (mu, f), (nu, f)],
                    [(nu, bk), (mu, f), (nu, f), (mu, bk)],
                ];
                for leaf in &leaves {
                    for (k, &(d, forward)) in leaf.iter().enumerate() {
                        if d != rho {
                            continue;
                        }
                        let cut = if forward { k } else { k + 1 };
                        let (w1, ex) = walk(e, &leaf[cut..]);
                        let bx = eb[plane / NDim].link(plane % NDim, ex);
                        let (w2, _) = walk(ex, &leaf[..cut]);
                        let term = w1.mul(&bx).mul(&w2);
                        acc = if forward {
                            acc.add(&term)
                        } else {
                            acc.sub(&term)
                        };
                    }
                }
            }
            acc.write_reals(out);
        });
    }
    m
}

/// What the pseudofermion actions need of an operator besides applying it. `Field` is the kind
/// of field the operator acts on: the actions reach their fields only through this trait and
/// `Vector`, so an operator in another layout or on another backend brings its own fields and
/// kernels, and the actions and the integrator stay as they are.
pub trait ForceOp: FermionOp<Self::Field> + Sized {
    type Field: Vector + 'static;
    /// The links the operator is made of, and the fields of matrices of the force.
    type Links: LinkField;
    /// The operator on the links `u`.
    fn set_links(&mut self, u: &Self::Links) -> Result<(), crate::fermion::GaugeError>;
    /// M of −2 Re ζ† δD η (dS = Re tr X M for δU = X U), without the clover term's part.
    fn derivative(&self, zeta: &Self::Field, eta: &Self::Field) -> Self::Links;
    /// The part of the clover term (coefficient κ c_SW) in Σ w M(ζ, η) over the pairs (w, ζ, η),
    /// on the links `v`: the insertions of all pairs are summed before the leaves are walked
    /// once. Panics for an operator without a clover term.
    fn clover_derivative(
        &self,
        kappa_csw: f64,
        v: &Self::Links,
        pairs: &[(f64, &Self::Field, &Self::Field)],
    ) -> Self::Links;
    /// A zero field of the shape the operator acts on (one vector).
    fn new_field(&self, lat: &Arc<Lattice>) -> Self::Field;
    /// Gaussian numbers of variance ½ for every real of `xi`, in Bridge++'s order.
    fn draw(&self, xi: &mut Self::Field, rng: &mut Mseries);
    /// `out = Γ5 inp`, the Γ5 of the operator (γ5 R for domain-wall fermions).
    fn gamma5(
        &self,
        work: &mut <Self as FermionOp<Self::Field>>::Work,
        out: &mut Self::Field,
        inp: &Self::Field,
    );
    /// `out = R inp` when the operator applies D R in place of D (`with_conditioned`); R = 1
    /// for most.
    fn right(&self, out: &mut Self::Field, inp: &Self::Field) {
        out.copy_from(inp);
    }
    /// The multigrid cycle of this operator from the test vectors of `setup` (`fresh`, `md`:
    /// as `MultigridSetup::cycle` takes them); none for an operator without a multigrid.
    fn multigrid<'a>(
        &'a self,
        _setup: &mut MultigridSetup,
        _fresh: bool,
        _md: bool,
    ) -> Option<Box<dyn LinearFn<Self::Field> + 'a>> {
        None
    }
    /// (D†D)⁻¹ b with the multigrid of domain-wall fermions, `pv` being D_PV (mass 1) on the
    /// same links; none for an operator without it.
    #[allow(clippy::too_many_arguments)]
    fn domain_wall_multigrid(
        &self,
        _pv: &Self,
        _setup: &mut super::DwfMultigridSetup,
        _kind: crate::hmc::SolveKind,
        _x: &mut Self::Field,
        _b: &Self::Field,
        _stop: Stop,
    ) -> Option<Result<SolveInfo, SolveError>> {
        None
    }
}

impl<G, D> ForceOp for crate::fermion::WilsonOp<f64, G, D>
where
    G: crate::kernel::GammaRepre + 'static,
    D: crate::fermion::DiagTerm<f64> + 'static,
{
    type Field = Psi;
    type Links = Field<f64, Gauge>;
    fn set_links(&mut self, u: &Field<f64, Gauge>) -> Result<(), crate::fermion::GaugeError> {
        self.set_gauge(u)
    }
    fn derivative(&self, zeta: &Psi, eta: &Psi) -> Field<f64, Gauge> {
        hop_derivative(self, zeta, eta)
    }
    fn clover_derivative(
        &self,
        kappa_csw: f64,
        v: &Field<f64, Gauge>,
        pairs: &[(f64, &Psi, &Psi)],
    ) -> Field<f64, Gauge> {
        clover_derivative(v, kappa_csw, pairs)
    }
    fn new_field(&self, lat: &Arc<Lattice>) -> Psi {
        Psi::spinor(lat, 1)
    }
    fn draw(&self, xi: &mut Psi, rng: &mut Mseries) {
        draw(xi, rng);
    }
    fn gamma5(&self, work: &mut Self::Work, out: &mut Psi, inp: &Psi) {
        self.mult_gamma5(work, out, inp);
    }
    fn multigrid<'a>(
        &'a self,
        setup: &mut MultigridSetup,
        fresh: bool,
        md: bool,
    ) -> Option<Box<dyn LinearFn<Psi> + 'a>> {
        Some(Box::new(setup.cycle(self, self.lattice(), fresh, md)))
    }
}

/// Domain-wall fermions: the hops are those of the Wilson kernel acting on b η − c Y η.
impl<G: crate::kernel::GammaRepre> ForceOp for crate::fermion::Mdwf<f64, G> {
    type Field = Psi;
    type Links = Field<f64, Gauge>;
    fn set_links(&mut self, u: &Field<f64, Gauge>) -> Result<(), crate::fermion::GaugeError> {
        self.set_gauge(u)
    }
    fn derivative(&self, zeta: &Psi, eta: &Psi) -> Field<f64, Gauge> {
        kernel_derivative(
            self.kernel(),
            self.hop_coefficient(),
            zeta,
            &self.kernel_input(eta),
        )
    }
    fn clover_derivative(
        &self,
        _kappa_csw: f64,
        _v: &Field<f64, Gauge>,
        _pairs: &[(f64, &Psi, &Psi)],
    ) -> Field<f64, Gauge> {
        unreachable!("domain-wall fermions have no clover term")
    }
    fn new_field(&self, lat: &Arc<Lattice>) -> Psi {
        Field::with_shape(lat, NColorSpinorReals, self.params().ls, 1, 1)
    }
    fn draw(&self, xi: &mut Psi, rng: &mut Mseries) {
        draw(xi, rng);
    }
    fn gamma5(&self, work: &mut Self::Work, out: &mut Psi, inp: &Psi) {
        self.mult_gamma5(work, out, inp);
    }
    fn right(&self, out: &mut Psi, inp: &Psi) {
        self.mult_q(out, inp, false);
    }
    fn domain_wall_multigrid(
        &self,
        pv: &Self,
        setup: &mut super::DwfMultigridSetup,
        kind: crate::hmc::SolveKind,
        x: &mut Psi,
        b: &Psi,
        stop: Stop,
    ) -> Option<Result<SolveInfo, SolveError>> {
        Some(super::dwf_multigrid::normal_solve(
            self, pv, setup, kind, x, b, stop,
        ))
    }
}

/// M of −2 Re ζ† δD η for `op` on the links `v`, with the clover term's part when the operator
/// has one (κ c_SW given).
pub(super) fn full_derivative<O: ForceOp>(
    op: &O,
    clover: Option<f64>,
    v: &O::Links,
    zeta: &O::Field,
    eta: &O::Field,
) -> O::Links {
    let mut m = op.derivative(zeta, eta);
    if let Some(kc) = clover {
        let c = op.clover_derivative(kc, v, &[(1.0, zeta, eta)]);
        m.add_scaled(1.0, &c);
    }
    m
}

/// Gaussian numbers of variance ½ for every real of `xi`, drawn as Bridge++ draws them for a
/// field with the spinors of a site's fifth dimension in its outer index.
pub(super) fn draw(xi: &mut Psi, rng: &mut Mseries) {
    let lat = xi.lattice().clone();
    let ls = xi.slab(0).len() / (NColorSpinorReals * lat.num_sites());
    rng.gauss_lex_global(&lat, NColorSpinorReals, ls, |s_5th, x, h| {
        xi.site_mut(0, x)[NColorSpinorReals * s_5th..NColorSpinorReals * (s_5th + 1)]
            .copy_from_slice(h);
    });
}

/// F = TA(M) for every link.
pub(crate) fn force_from(m: &Field<f64, Gauge>) -> Field<f64, Gauge> {
    crate::gauge::count::projections(m.num_sites());
    let mut f = Field::<f64, Gauge>::gauge(m.lattice());
    for mu in 0..NDim {
        for_sites(f.slab_mut(mu), NLinkMatrixReals, |x, out| {
            traceless_antihermitian(&link(m, mu, x)).write_reals(out);
        });
    }
    f
}

/// The force of an action whose derivative M (dS = Re tr X M for δV = X V) is known for the
/// smeared links V of `u`: carried back to `u` and projected.
pub fn smeared_force(
    m_v: &Field<f64, Gauge>,
    u: &Field<f64, Gauge>,
    smearing: Option<&GaugeSmearing>,
    levels: &[Field<f64, Gauge>],
) -> Field<f64, Gauge> {
    let Some(smearing) = smearing.filter(|s| s.steps > 0) else {
        return force_from(m_v);
    };
    let sites = u.lattice().num_sites();
    crate::gauge::count::products(sites);
    let v = levels.last().expect("the smeared links");
    let lat = u.lattice();
    // Σ' = V† M.
    let mut sigma = Field::<f64, Gauge>::gauge(lat);
    for mu in 0..NDim {
        for_sites(sigma.slab_mut(mu), NLinkMatrixReals, |x, out| {
            link(v, mu, x).adj().mul(&link(m_v, mu, x)).write_reals(out);
        });
    }
    let sigma = smearing.chain(sigma, u, levels);
    let mut m = Field::<f64, Gauge>::gauge(lat);
    for mu in 0..NDim {
        for_sites(m.slab_mut(mu), NLinkMatrixReals, |x, out| {
            link(u, mu, x).mul(&link(&sigma, mu, x)).write_reals(out);
        });
    }
    crate::gauge::count::products(sites);
    force_from(&m)
}

/// γ5 of an operator as a map.
pub(super) struct Gamma5<'a, O: ForceOp> {
    pub(super) op: &'a O,
    pub(super) work: <O as FermionOp<O::Field>>::Work,
}

impl<O: ForceOp> LinearFn<O::Field> for Gamma5<'_, O> {
    fn mult(&mut self, out: &mut O::Field, inp: &O::Field) {
        self.op.gamma5(&mut self.work, out, inp);
    }
}

/// (A†A)⁻¹ b for A = `op`, from the guess in `z`, with an action's solver and
/// preconditioner; `pv`: the Pauli-Villars operator of a ratio, which the domain-wall
/// multigrid is made over; `kind`: which solve of the trajectory this is.
/// `single`: mixed precision, CG in single precision corrected in double (`hmc::mixed`).
#[allow(clippy::too_many_arguments)]
pub(super) fn normal_solve<O: ForceOp>(
    (op, pv): (&O, Option<&O>),
    solver: NormalSolver,
    pre: &mut Preconditioner,
    single: Option<&mut Single<O>>,
    kind: crate::hmc::SolveKind,
    z: &mut O::Field,
    b: &O::Field,
    stop: Stop,
) -> Result<SolveInfo, SolveError> {
    let crate::hmc::SolveKind { fresh, force: md } = kind;
    let mut d = Bound::new(op, Variant::D);
    if let Some(single) = single {
        assert!(
            solver == NormalSolver::Cg && matches!(pre, Preconditioner::None),
            "mixed precision is for CG without a preconditioner"
        );
        return super::mixed_normal(&mut d, single.as_mut(), z, b, stop);
    }
    match pre {
        Preconditioner::None => solver.solve(&mut d, Pre::None, z, b, stop),
        Preconditioner::Chebyshev { steps, ratio, hi } => chebyshev_cg(
            &mut d,
            Bound::new(op, Variant::D),
            (*steps, *ratio, hi),
            fresh,
            z,
            b,
            stop,
        ),
        Preconditioner::Multigrid(setup) => {
            let mut cycle = op
                .multigrid(setup, fresh, md)
                .expect("the operator has a multigrid");
            let mut gamma = Gamma5 {
                op,
                work: op.work(),
            };
            let pre = Pre::Hermitian {
                m: &mut *cycle,
                gamma: &mut gamma,
            };
            solver.solve(&mut d, pre, z, b, stop)
        }
        Preconditioner::DomainWallMultigrid(setup) => {
            let result = op
                .domain_wall_multigrid(
                    pv.expect("the multigrid of the ratio over Pauli-Villars fields"),
                    setup,
                    kind,
                    z,
                    b,
                    stop,
                )
                .expect("an operator with the domain-wall multigrid");
            super::solve::cg_after_multigrid(&mut d, setup, result, z, b, stop)
        }
    }
}

/// The single-precision operator of an action, for mixed precision.
pub(crate) type Single<O> =
    Box<dyn super::SingleNormal<<O as ForceOp>::Field, <O as ForceOp>::Links>>;

/// Two degenerate flavors, S = φ† (D†D)⁻¹ φ, with D the operator `op` on the links smeared
/// by `smearing` (none: the links themselves). (D†D)⁻¹ by CG to |r|²/|b|² < `stop`.
pub struct TwoFlavor<O: ForceOp> {
    pub op: O,
    pub smearing: Option<GaugeSmearing>,
    /// The solves for the force and for the energy.
    pub(crate) stop_md: Stop,
    pub(crate) stop_h: Stop,
    /// How (D†D)⁻¹ is computed (CG by default).
    pub solver: NormalSolver,
    pub preconditioner: Preconditioner,
    conditioned: Option<O>,
    /// No solve yet since the pseudofermions were drawn.
    fresh: bool,
    phi: Option<O::Field>,
    /// CG iterations of the last solve.
    pub(crate) last_iterations: usize,
    /// CG iterations of all force solves so far.
    pub md_iterations: usize,
    /// κ c_SW when the operator has a clover term (`with_clover`).
    clover: Option<f64>,
    /// The initial guess of the force solves (none by default).
    pub(crate) guess: Chrono<O::Field>,
    /// Mixed precision: the operator in single precision (`with_single`).
    single: Option<Single<O>>,
    meter: super::solve::CostMeter,
}

impl<O: ForceOp> TwoFlavor<O> {
    pub fn new(op: O, smearing: Option<GaugeSmearing>, stop_md: Stop, stop_h: Stop) -> Self {
        Self {
            op,
            smearing,
            stop_md,
            stop_h,
            solver: NormalSolver::Cg,
            preconditioner: Preconditioner::None,
            conditioned: None,
            fresh: true,
            phi: None,
            last_iterations: 0,
            md_iterations: 0,
            clover: None,
            guess: Chrono::new(0),
            single: None,
            meter: Default::default(),
        }
    }

    /// Mixed precision: CG in single precision with `single` (the operator that is solved, in
    /// single precision), corrected in double; with CG and no preconditioner.
    pub(crate) fn with_single(mut self, single: Single<O>) -> Self {
        self.single = Some(single);
        self
    }

    pub(crate) fn with_solver(mut self, solver: NormalSolver) -> Self {
        self.solver = solver;
        self
    }

    /// The preconditioner of the solves; it must suit the solver (`Preconditioner`).
    pub(crate) fn with_preconditioner(mut self, preconditioner: Preconditioner) -> Self {
        self.preconditioner = preconditioner;
        self
    }

    /// Solve with `op`, which applies D R for a Hermitian R within a site (`ForceOp::right`) and
    /// is better conditioned than D: (D†D)⁻¹ = R ((D R)†(D R))⁻¹ R. Domain-wall fermions: the
    /// operator with Neff's α.
    pub(crate) fn with_conditioned(mut self, op: O) -> Self {
        self.conditioned = Some(op);
        self
    }

    /// The operator has the clover term with coefficient κ c_SW: its force is added.
    pub fn with_clover(mut self, kappa_csw: f64) -> Self {
        self.clover = Some(kappa_csw);
        self
    }

    /// Start the force solves from the best combination of the last `depth` solutions
    /// (`Chrono`); 0: from zero.
    pub fn with_guess(mut self, depth: usize) -> Self {
        self.guess = Chrono::new(depth);
        self
    }

    /// The operator on the (smeared) links; the smeared levels, for the force.
    fn set_links(&mut self, links: &Links<O::Links>) -> Rc<Vec<O::Links>> {
        let levels = links.levels(self.smearing.as_ref());
        self.op
            .set_links(levels.last().unwrap_or(links.thin))
            .expect("the links suit the operator");
        if let Some(a) = self.conditioned.as_mut() {
            a.set_links(levels.last().unwrap_or(links.thin))
                .expect("the links suit the operator");
        }
        if let Some(s) = self.single.as_mut() {
            s.set_links(levels.last().unwrap_or(links.thin));
        }
        levels
    }

    /// (D†D)⁻¹ φ; for the force (`md`) from the guess.
    fn solve(&mut self, stop: Stop, md: bool) -> Result<O::Field, SolveError> {
        let phi = self.phi.as_ref().expect("pseudofermions drawn");
        let a = self.conditioned.as_ref().unwrap_or(&self.op);
        let (mut b, mut z) = (phi.zeros_like(), phi.zeros_like());
        a.right(&mut b, phi);
        if md {
            let mut d = Bound::new(a, Variant::D);
            self.guess.guess(&mut Normal::new(&mut d, &b), &b, &mut z);
        }
        let kind = crate::hmc::SolveKind {
            fresh: std::mem::take(&mut self.fresh),
            force: md,
        };
        let pre = &mut self.preconditioner;
        let single = self.single.as_mut();
        let start = std::time::Instant::now();
        let info = normal_solve((a, None), self.solver, pre, single, kind, &mut z, &b, stop)?;
        self.meter.add(start, info.iterations);
        self.last_iterations = info.iterations;
        if md {
            self.md_iterations += info.iterations;
            self.guess.record(&z);
        }
        let mut x = phi.zeros_like();
        a.right(&mut x, &z);
        Ok(x)
    }

    /// The heat bath: φ = D† ξ, ξ Gaussian (variance ½ per real component) drawn in Bridge++'s
    /// order; returns |ξ|², the action of φ.
    pub fn langevin(&mut self, links: &Links<O::Links>, rng: &mut Mseries) -> f64 {
        self.set_links(links);
        let mut xi = self.op.new_field(LinkField::lattice(links.thin));
        self.op.draw(&mut xi, rng);
        let mut phi = xi.zeros_like();
        let mut work = self.op.work();
        self.op.mult(&mut work, &mut phi, &xi, Variant::Dagger);
        self.phi = Some(phi);
        self.fresh = true;
        self.guess.clear();
        let mut n = [0.0];
        xi.norm_sqr(&mut n);
        n[0]
    }

    /// S = φ† (D†D)⁻¹ φ.
    pub fn hamiltonian(&mut self, links: &Links<O::Links>) -> f64 {
        self.set_links(links);
        let v = converged(self.solve(self.stop_h, false), "the solve for the energy");
        let mut d = [C64::ZERO];
        v.dot(self.phi.as_ref().expect("drawn"), &mut d);
        d[0].re
    }

    pub fn force(&mut self, links: &Links<O::Links>) -> O::Links {
        let levels = self.set_links(links);
        let eta = converged(self.solve(self.stop_md, true), "the solve for the force");
        let mut zeta = eta.zeros_like();
        let mut work = self.op.work();
        self.op.mult(&mut work, &mut zeta, &eta, Variant::D);
        let v = levels.last().unwrap_or(links.thin);
        let m = full_derivative(&self.op, self.clover, v, &zeta, &eta);
        O::Links::smeared_force(&m, links.thin, self.smearing.as_ref(), &levels)
    }
}

/// Two flavors over two Pauli-Villars flavors, det(D†D)/det(D_PV†D_PV), as Bridge++'s
/// `Action_F_Ratio_lex` writes it with H = Γ5 D: S = φ† H_PV (H†H)⁻¹ H_PV† φ, φ drawn as
/// H_PV (H_PV†H_PV)⁻¹ H† ξ so that S = |ξ|² at the start.
pub struct TwoFlavorRatio<O: ForceOp> {
    pub op: O,
    pub pv: O,
    pub smearing: Option<GaugeSmearing>,
    pub(crate) stop_md: Stop,
    pub(crate) stop_h: Stop,
    /// How (D†D)⁻¹ is computed (CG by default).
    pub solver: NormalSolver,
    /// Of the solves with the operator; those with the denominator have none.
    pub preconditioner: Preconditioner,
    conditioned: Option<O>,
    fresh: bool,
    phi: Option<O::Field>,
    /// κ c_SW of the operator and of the denominator when they have a clover term.
    clover: Option<(f64, f64)>,
    /// Mixed precision: the operator in single precision (`with_single`).
    single: Option<Single<O>>,
    /// The Pauli-Villars operator the multigrid is built on, where the denominator has another mass.
    multigrid_pv: Option<O>,
    meter: super::solve::CostMeter,
}

impl<O: ForceOp> TwoFlavorRatio<O> {
    pub fn new(op: O, pv: O, smearing: Option<GaugeSmearing>, stop_md: Stop, stop_h: Stop) -> Self {
        Self {
            op,
            pv,
            smearing,
            stop_md,
            stop_h,
            solver: NormalSolver::Cg,
            preconditioner: Preconditioner::None,
            conditioned: None,
            fresh: true,
            phi: None,
            clover: None,
            single: None,
            multigrid_pv: None,
            meter: Default::default(),
        }
    }

    /// The multigrid of `op` is built on the Pauli-Villars operator `pv` (mass 1) where the
    /// denominator of the action has another mass (Hasenbusch).
    pub(crate) fn with_multigrid_pauli_villars(mut self, pv: Option<O>) -> Self {
        self.multigrid_pv = pv;
        self
    }

    /// Mixed precision in the solves with the operator: CG in single precision with `single`
    /// (the operator that is solved, in single precision), corrected in double; with CG and no
    /// preconditioner.
    pub(crate) fn with_single(mut self, single: Single<O>) -> Self {
        self.single = Some(single);
        self
    }

    pub(crate) fn with_solver(mut self, solver: NormalSolver) -> Self {
        self.solver = solver;
        self
    }

    /// The preconditioner of the solves; it must suit the solver (`Preconditioner`).
    pub(crate) fn with_preconditioner(mut self, preconditioner: Preconditioner) -> Self {
        self.preconditioner = preconditioner;
        self
    }

    /// Solve with `op`, which applies D R for a Hermitian R within a site (`ForceOp::right`) and
    /// is better conditioned than D: (D†D)⁻¹ = R ((D R)†(D R))⁻¹ R. Domain-wall fermions: the
    /// operator with Neff's α.
    pub(crate) fn with_conditioned(mut self, op: O) -> Self {
        self.conditioned = Some(op);
        self
    }

    /// Both operators have the clover term, with coefficients κ c_SW `op` and `pv`.
    pub fn with_clover(mut self, op: f64, pv: f64) -> Self {
        self.clover = Some((op, pv));
        self
    }

    fn set_links(&mut self, links: &Links<O::Links>) -> Rc<Vec<O::Links>> {
        let levels = links.levels(self.smearing.as_ref());
        let v = levels.last().unwrap_or(links.thin);
        self.op.set_links(v).expect("the links suit the operator");
        self.pv.set_links(v).expect("the links suit the operator");
        if let Some(pv) = self.multigrid_pv.as_mut() {
            pv.set_links(v).expect("the links suit the operator");
        }
        if let Some(a) = self.conditioned.as_mut() {
            a.set_links(v).expect("the links suit the operator");
        }
        if let Some(s) = self.single.as_mut() {
            s.set_links(v);
        }
        levels
    }

    /// (D†D)⁻¹ b for the operator `op` (over `pv` for the domain-wall multigrid).
    #[allow(clippy::too_many_arguments)]
    fn solve(
        solver: NormalSolver,
        (op, pv): (&O, Option<&O>),
        pre: &mut Preconditioner,
        single: Option<&mut Single<O>>,
        kind: crate::hmc::SolveKind,
        b: &O::Field,
        stop: Stop,
    ) -> (O::Field, usize) {
        let (mut rb, mut z, mut x) = (b.zeros_like(), b.zeros_like(), b.zeros_like());
        op.right(&mut rb, b);
        let info = converged(
            normal_solve((op, pv), solver, pre, single, kind, &mut z, &rb, stop),
            "the solve",
        );
        op.right(&mut x, &z);
        (x, info.iterations)
    }

    /// (D†D)⁻¹ b for the operator of the action, with its preconditioner.
    fn solve_op(&mut self, b: &O::Field, stop: Stop, md: bool) -> O::Field {
        let kind = crate::hmc::SolveKind {
            fresh: std::mem::take(&mut self.fresh),
            force: md,
        };
        let op = self.conditioned.as_ref().unwrap_or(&self.op);
        let pre = &mut self.preconditioner;
        let single = self.single.as_mut();
        let start = std::time::Instant::now();
        let (x, iterations) = Self::solve(
            self.solver,
            (op, Some(self.multigrid_pv.as_ref().unwrap_or(&self.pv))),
            pre,
            single,
            kind,
            b,
            stop,
        );
        self.meter.add(start, iterations);
        x
    }

    fn apply(op: &O, v: &O::Field, variant: Variant) -> O::Field {
        let mut out = v.zeros_like();
        op.mult(&mut op.work(), &mut out, v, variant);
        out
    }

    /// Γ5 of the operator (γ5 R for domain-wall fermions).
    fn gamma5(op: &O, v: &O::Field) -> O::Field {
        let mut out = v.zeros_like();
        op.gamma5(&mut op.work(), &mut out, v);
        out
    }

    pub fn langevin(&mut self, links: &Links<O::Links>, rng: &mut Mseries) -> f64 {
        self.set_links(links);
        let mut xi = self.op.new_field(LinkField::lattice(links.thin));
        self.op.draw(&mut xi, rng);
        // H† ξ = D† Γ5 ξ.
        let v2 = Self::apply(&self.op, &Self::gamma5(&self.op, &xi), Variant::Dagger);
        let none = &mut Preconditioner::None;
        // CG for the denominator with the domain-wall multigrid: the two-step solvers do not
        // converge on the domain-wall operator itself.
        let (solver, stop) = match self.preconditioner {
            Preconditioner::DomainWallMultigrid(_) => (NormalSolver::Cg, stop_for_cg(self.stop_h)),
            _ => (self.solver, self.stop_h),
        };
        let start = std::time::Instant::now();
        let (v1, iterations) = Self::solve(
            solver,
            (&self.pv, None),
            none,
            None,
            crate::hmc::SolveKind {
                fresh: false,
                force: false,
            },
            &v2,
            stop,
        );
        self.meter.add(start, iterations);
        self.fresh = true;
        self.phi = Some(Self::apply(&self.pv, &v1, Variant::Gamma5D));
        let mut n = [0.0];
        xi.norm_sqr(&mut n);
        n[0]
    }

    /// H_PV† φ = D_PV† Γ5 φ.
    fn v1(&self) -> O::Field {
        let phi = self.phi.as_ref().expect("pseudofermions drawn");
        Self::apply(&self.pv, &Self::gamma5(&self.pv, phi), Variant::Dagger)
    }

    pub fn hamiltonian(&mut self, links: &Links<O::Links>) -> f64 {
        self.set_links(links);
        let v1 = self.v1();
        let v2 = self.solve_op(&v1, self.stop_h, false);
        let mut d = [C64::ZERO];
        v1.dot(&v2, &mut d);
        d[0].re
    }

    /// dS = −2 Re (D v2)† δD v2 + 2 Re (Γ5 φ)† δD_PV v2, v2 = (D†D)⁻¹ H_PV† φ.
    pub fn force(&mut self, links: &Links<O::Links>) -> O::Links {
        let levels = self.set_links(links);
        let v1 = self.v1();
        let v = levels.last().unwrap_or(links.thin);
        let v2 = self.solve_op(&v1, self.stop_md, true);
        let dv2 = Self::apply(&self.op, &v2, Variant::D);
        let mut m = full_derivative(&self.op, self.clover.map(|c| c.0), v, &dv2, &v2);
        let g5phi = Self::gamma5(&self.pv, self.phi.as_ref().expect("drawn"));
        let m_pv = full_derivative(&self.pv, self.clover.map(|c| c.1), v, &g5phi, &v2);
        m.add_scaled(-1.0, &m_pv);
        O::Links::smeared_force(&m, links.thin, self.smearing.as_ref(), &levels)
    }
}

impl<O: ForceOp> MdAction<O::Links> for TwoFlavor<O> {
    fn langevin(&mut self, links: &Links<O::Links>, rng: &mut Mseries) -> f64 {
        TwoFlavor::langevin(self, links, rng)
    }
    fn hamiltonian(&mut self, links: &Links<O::Links>) -> f64 {
        TwoFlavor::hamiltonian(self, links)
    }
    fn force(&mut self, links: &Links<O::Links>) -> O::Links {
        TwoFlavor::force(self, links)
    }
    fn take_cost(&mut self) -> Option<super::SolveCost> {
        Some(self.meter.take(&self.preconditioner))
    }
}

impl<O: ForceOp> MdAction<O::Links> for TwoFlavorRatio<O> {
    fn langevin(&mut self, links: &Links<O::Links>, rng: &mut Mseries) -> f64 {
        TwoFlavorRatio::langevin(self, links, rng)
    }
    fn hamiltonian(&mut self, links: &Links<O::Links>) -> f64 {
        TwoFlavorRatio::hamiltonian(self, links)
    }
    fn force(&mut self, links: &Links<O::Links>) -> O::Links {
        TwoFlavorRatio::force(self, links)
    }
    fn take_cost(&mut self) -> Option<super::SolveCost> {
        Some(self.meter.take(&self.preconditioner))
    }
    fn domain_wall_multigrid(&mut self) -> Option<&mut super::DwfMultigridSetup> {
        self.preconditioner.domain_wall_multigrid()
    }
}
