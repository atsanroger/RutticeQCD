//! The solves of the pseudofermion actions: x = (A†A)⁻¹ b for the operator A of an action (D,
//! or its Schur complement on the even sites), and their preconditioners.

use super::fermion_action::Psi;
use crate::fermion::HopTerms;
use crate::solver::preconditioner::multigrid::{
    random_vectors, Multigrid, MultigridBackend, MultigridParams, WilsonMultigrid, WilsonOnCpu,
};
use crate::solver::{
    largest_magnitude, refine_normal, BiCgStab, Cg, Chebyshev, Fgmres, Gcr, SolveError, SolveInfo,
    Solver, Stop,
};
use crate::{Adjoint, Lattice, LinearFn, LinearOp, Normal, Vector, C64};
use std::sync::Arc;

/// How (A†A)⁻¹ b is computed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormalSolver {
    /// CG on A†A.
    #[default]
    Cg,
    /// Two solves, A† y = b and then A x = y, by BiCGStab, repeated on the residual of
    /// A†A x = b until that is below the tolerance.
    BiCgStab,
    /// The same with FGMRES restarted after this many steps.
    Fgmres(usize),
    /// The same with GCR truncated to this many directions.
    Gcr(usize),
}

/// The preconditioner of one solve.
pub enum Pre<'a, V> {
    None,
    /// An approximation of (A†A)⁻¹ that is Hermitian, positive and the same map at every step:
    /// for CG.
    Normal(&'a mut dyn LinearFn<V>),
    /// An approximation `m` of A⁻¹, and Γ with A† = Γ A Γ (Wilson and clover fermions: γ5), for
    /// the two-step solvers: A† y = r is then solved as y = Γ A⁻¹ Γ r, with the same `m`.
    Hermitian {
        m: &'a mut dyn LinearFn<V>,
        gamma: &'a mut dyn LinearFn<V>,
    },
}

/// Γ with A† = Γ A Γ, and an approximate inverse `m` of A if there is one.
pub(super) struct Hermitian<'a, V> {
    pub(super) gamma: &'a mut dyn LinearFn<V>,
    pub(super) m: Option<&'a mut dyn LinearFn<V>>,
}

impl NormalSolver {
    /// `x` holds the initial guess on entry. The info has the true |b − A†A x|²/|b|² and the
    /// iterations of all the solves. Panics for a preconditioner that is not of the solver's
    /// kind.
    pub fn solve<V: Vector>(
        self,
        a: &mut dyn LinearOp<V>,
        pre: Pre<'_, V>,
        x: &mut V,
        b: &V,
        stop: Stop,
    ) -> Result<SolveInfo, SolveError> {
        if self == NormalSolver::Cg {
            let m = match pre {
                Pre::None => None,
                Pre::Normal(m) => Some(m),
                Pre::Hermitian { .. } => panic!("CG takes a preconditioner of A†A"),
            };
            return Cg::new(stop).solve(&mut Normal::new(a, b), m, x, b);
        }
        let hermitian = match pre {
            Pre::None => None,
            Pre::Hermitian { m, gamma } => Some(Hermitian { gamma, m: Some(m) }),
            Pre::Normal(_) => panic!("the two-step solvers take a preconditioner of A"),
        };
        self.two_step(a, hermitian, 0.0, x, b, stop)
    }

    /// x = (A†A + μ²)⁻¹ b through the Hermitian ΓA of an A with A† = Γ A Γ:
    /// A†A + μ² = Γ (A + iμΓ) Γ (A − iμΓ), two solves with the approximate inverse `m` of A.
    pub(super) fn shifted<V: Vector>(
        self,
        a: &mut dyn LinearOp<V>,
        hermitian: Hermitian<'_, V>,
        mu: f64,
        x: &mut V,
        b: &V,
        stop: Stop,
    ) -> Result<SolveInfo, SolveError> {
        self.two_step(a, Some(hermitian), mu, x, b, stop)
    }

    /// The two solves of (A†A + μ²) x = b, repeated on its residual until that is below the
    /// tolerance: with Γ, (A + iμΓ) w = Γ r and then (A − iμΓ) e = Γ w, both with `m`; without
    /// (μ = 0), A† w = r and then A e = w.
    fn two_step<V: Vector>(
        self,
        a: &mut dyn LinearOp<V>,
        mut hermitian: Option<Hermitian<'_, V>>,
        mu: f64,
        x: &mut V,
        b: &V,
        stop: Stop,
    ) -> Result<SolveInfo, SolveError> {
        let mut w = b.zeros_like();
        let mut correct =
            |a: &mut dyn LinearOp<V>, _: &mut V, e: &mut V, r: &V, t: &mut V, _: &[f64]| {
                let mut iterations = 0;
                match hermitian.as_mut() {
                    None => {
                        w.set_zero();
                        e.set_zero();
                        iterations += self.one(&mut Adjoint(&mut *a), None, &mut w, r, stop)?;
                        iterations += self.one(&mut &mut *a, None, e, &w, stop)?;
                    }
                    Some(Hermitian { gamma, m }) => {
                        for sign in [1.0, -1.0] {
                            // The right-hand side of this half: Γ r, then Γ w.
                            gamma.mult(t, if sign > 0.0 { r } else { &w });
                            e.set_zero();
                            let mut twisted = Twisted {
                                a: &mut *a,
                                gamma: &mut **gamma,
                                mu: sign * mu,
                                turned: b.zeros_like(),
                            };
                            let pre = m.as_mut().map(|m| &mut **m as &mut dyn LinearFn<V>);
                            iterations += self.one(&mut twisted, pre, e, t, stop)?;
                            if sign > 0.0 {
                                w.copy_from(e);
                            }
                        }
                    }
                }
                Ok(iterations)
            };
        refine_normal(a, mu * mu, x, b, stop, &mut correct)
    }

    /// One solve A x = b from zero; its iterations. Not reaching the tolerance is left to the
    /// residual of the normal system to find.
    fn one<V: Vector>(
        self,
        a: &mut dyn LinearFn<V>,
        m: Option<&mut dyn LinearFn<V>>,
        x: &mut V,
        b: &V,
        stop: Stop,
    ) -> Result<usize, SolveError> {
        let solved = match self {
            NormalSolver::Cg => unreachable!("CG works on the normal system"),
            NormalSolver::BiCgStab => BiCgStab::new(stop).solve(a, m, x, b),
            NormalSolver::Fgmres(steps) => {
                let cycles = Stop {
                    max_iterations: steps,
                    max_restarts: stop.max_iterations / steps.max(1),
                    ..stop
                };
                Fgmres::new(cycles).solve(a, m, x, b)
            }
            NormalSolver::Gcr(k) => Gcr::new(stop, k).solve(a, m, x, b),
        };
        match solved {
            Ok(info) | Err(SolveError::NotConverged(info)) => Ok(info.iterations),
            Err(e) => Err(e),
        }
    }
}

/// A + iμΓ (A itself at μ = 0).
struct Twisted<'a, V> {
    a: &'a mut dyn LinearOp<V>,
    gamma: &'a mut dyn LinearFn<V>,
    mu: f64,
    turned: V,
}

impl<V: Vector> LinearFn<V> for Twisted<'_, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        self.a.mult(out, inp);
        if self.mu != 0.0 {
            crate::fit(&mut self.turned, inp);
            self.gamma.mult(&mut self.turned, inp);
            out.axpy(
                &vec![C64::new(0.0, self.mu); inp.num_vectors()],
                &self.turned,
            );
        }
    }
}

/// The multigrid of Wilson and clover fermions along a trajectory: the test vectors are kept,
/// and the cycle of every solve is made from them for the operator on the links of that solve.
pub struct MultigridSetup {
    pub params: MultigridParams,
    /// The test vectors are improved (a full setup) when the pseudofermions are drawn and after
    /// every this many force solves; 0: never within a trajectory.
    pub(crate) refresh_every: usize,
    /// A full setup starts from the vectors of the one before, improved this many times; none:
    /// from random vectors.
    pub(crate) reuse: Option<usize>,
    /// The test vectors of the last setup, in the fields of its backend (`Psi` on the CPU,
    /// `DeviceSpinor` on the device).
    vectors: Option<Box<dyn std::any::Any>>,
    since: usize,
}

impl MultigridSetup {
    pub fn new(params: MultigridParams, refresh_every: usize) -> Self {
        Self {
            params,
            refresh_every,
            reuse: None,
            vectors: None,
            since: 0,
        }
    }

    /// Start every full setup but the first from the test vectors of the one before, improved
    /// `iterations` times (0: smoothed once): the links of consecutive setups are close.
    pub(crate) fn reusing_vectors(mut self, iterations: usize) -> Self {
        self.reuse = Some(iterations);
        self
    }

    /// The cycle for `op`. `fresh`: the first solve since the pseudofermions were drawn; `md`:
    /// a solve for the force.
    pub(super) fn cycle<'a, O: HopTerms<Psi>>(
        &mut self,
        op: &'a O,
        lat: &Arc<Lattice>,
        fresh: bool,
        md: bool,
    ) -> Multigrid<'a, O, f64> {
        self.cycle_on(WilsonOnCpu::new(op), lat, fresh, md, |p| {
            random_vectors::<f64>(lat, 1, p.num_test_vectors, p.seed)
        })
    }

    /// The cycle on any backend: a full setup when the pseudofermions were drawn or
    /// `refresh_every` force solves ago (from the kept test vectors improved `reuse` times, or
    /// from `random` ones), else from the kept test vectors as they are, only the coarse
    /// operator made again.
    pub(crate) fn cycle_on<'a, B: MultigridBackend<'a>>(
        &mut self,
        backend: B,
        lat: &Arc<Lattice>,
        fresh: bool,
        md: bool,
        random: impl FnOnce(&MultigridParams) -> B::Fine,
    ) -> WilsonMultigrid<'a, B>
    where
        B::Fine: 'static,
    {
        let due = fresh || (self.refresh_every > 0 && self.since >= self.refresh_every);
        let kept = self
            .vectors
            .take()
            .and_then(|v| v.downcast::<B::Fine>().ok())
            .map(|v| *v);
        let p = &self.params;
        let cycle = match (kept, due, self.reuse) {
            (Some(vectors), false, _) => {
                WilsonMultigrid::from_parameters(backend, lat, p, vectors, false, 0)
            }
            (Some(vectors), true, Some(iterations)) => {
                WilsonMultigrid::from_parameters(backend, lat, p, vectors, true, iterations)
            }
            _ => WilsonMultigrid::from_parameters(
                backend,
                lat,
                p,
                random(p),
                true,
                p.setup_iterations,
            ),
        }
        .expect("the multigrid setup succeeds");
        if due {
            self.since = 0;
        }
        if md {
            self.since += 1;
        }
        self.vectors = Some(Box::new(cycle.test_vectors()));
        cycle
    }
}

/// The start of the message of the panic of a solve that failed: the trajectory cannot go on
/// (`app::hmc` makes it the error of the run).
pub(crate) const SOLVE_FAILED: &str = "a solve of HMC failed";

/// The result of the solve `what`, which must have converged: a force or an energy of a solution
/// short of its tolerance would make the trajectory wrong.
pub(super) fn converged<T>(result: Result<T, SolveError>, what: &str) -> T {
    result.unwrap_or_else(|e| panic!("{SOLVE_FAILED} ({what}): {e}"))
}

/// The cost of an action's solves, kept until it is taken (`MdAction::take_cost`).
#[derive(Default)]
pub(super) struct CostMeter {
    cost: super::SolveCost,
    /// The multigrid's seconds and counts when the cost was last taken.
    seen: (super::Seconds, [usize; 3]),
}

impl CostMeter {
    /// A solve that began at `start` and took `iterations`.
    pub(super) fn add(&mut self, start: std::time::Instant, iterations: usize) {
        self.cost.solves += 1;
        self.cost.iterations += iterations;
        self.cost.seconds += start.elapsed().as_secs_f64();
    }

    /// The cost so far, with what the multigrid of `pre` made, and a fresh start.
    pub(super) fn take(&mut self, pre: &Preconditioner) -> super::SolveCost {
        let mut cost = std::mem::take(&mut self.cost);
        if let Preconditioner::DomainWallMultigrid(s) = pre {
            let (seconds, [rebuilds, reuses, finished_by_cg]) = self.seen;
            cost.setup_seconds = s.seconds.setup - seconds.setup;
            cost.rebuild_seconds = s.seconds.rebuild - seconds.rebuild;
            cost.rebuilds = s.rebuilds - rebuilds;
            cost.reuses = s.reuses - reuses;
            cost.finished_by_cg = s.finished_by_cg - finished_by_cg;
            self.seen = (s.seconds, [s.rebuilds, s.reuses, s.finished_by_cg]);
        }
        cost
    }
}

/// The stopping rule of an action with the domain-wall multigrid, for its solves by CG. The
/// iterations of the file are those of the multigrid's GCR (a few hundred). CG at a small mass
/// needs thousands (24⁴, m 0.001, about 6400 per solve), so at least 50000 for it.
pub(crate) fn stop_for_cg(stop: Stop) -> Stop {
    Stop {
        max_iterations: stop.max_iterations.max(50_000),
        ..stop
    }
}

/// The result of the domain-wall multigrid, or where it stalled even after making its parts again
/// (`hmc::dwf_multigrid`), CG on the normal equations of `a` from the solution so far, with a
/// warning: a trajectory is not lost to the multigrid. With `stop_on_failure` the failure is
/// returned instead, and the run ends.
pub(crate) fn cg_after_multigrid<V: Vector>(
    a: &mut dyn LinearOp<V>,
    setup: &mut super::DwfMultigridSetup,
    result: Result<SolveInfo, SolveError>,
    z: &mut V,
    b: &V,
    stop: Stop,
) -> Result<SolveInfo, SolveError> {
    let what_next = match setup.stop_on_failure {
        true => "the run ends (MultiGrid_HMC.if_failure : Stop)",
        false => "CG finishes the solve",
    };
    let solve = setup.solve_at_work();
    let done = match &result {
        Err(SolveError::NotConverged(info)) => {
            crate::notice::warn(format_args!(
                "{solve}: the multigrid did not converge (|r|^2/|b|^2 {:.1e}); {what_next}",
                info.residual_sqr.iter().fold(0.0_f64, |m, r| m.max(*r))
            ));
            info.iterations
        }
        // A breakdown of GCR or FGMRES (a direction that vanished, a value not finite): CG from
        // the solution so far where it is finite, else from 0.
        Err(SolveError::Breakdown { iterations, what }) => {
            let mut sizes = vec![0.0; z.num_vectors()];
            z.norm_sqr(&mut sizes);
            let finite = sizes.iter().all(|s| s.is_finite());
            if !finite {
                *z = z.zeros_like();
            }
            crate::notice::warn(format_args!(
                "{solve}: the multigrid broke down ({what}); {what_next}{}",
                match (setup.stop_on_failure, finite) {
                    (true, _) => "",
                    (false, true) => " from the solution so far",
                    (false, false) => " from 0",
                }
            ));
            *iterations
        }
        _ => return result,
    };
    if setup.stop_on_failure {
        return result;
    }
    setup.finished_by_cg += 1;
    NormalSolver::Cg
        .solve(a, Pre::None, z, b, stop_for_cg(stop))
        .map(|mut info| {
            info.iterations += done;
            info
        })
}

/// The preconditioner of an action's solves.
#[derive(Default)]
pub enum Preconditioner {
    #[default]
    None,
    /// For CG: `steps` steps of Chebyshev iteration on A†A for [hi/`ratio`, hi], hi from a power
    /// iteration when the pseudofermions are drawn.
    Chebyshev {
        steps: usize,
        ratio: f64,
        hi: Option<f64>,
    },
    /// For the two-step solvers of Wilson and clover fermions.
    Multigrid(Box<MultigridSetup>),
    /// The multigrid of domain-wall fermions over Pauli-Villars fields (`hmc::dwf_multigrid`):
    /// for the Ratio action of D over D_PV of mass 1; the operators without Neff's α, which the
    /// setup takes (`DwfMultigridSetup::alpha`).
    DomainWallMultigrid(Box<super::DwfMultigridSetup>),
}

impl Preconditioner {
    /// The setup of the domain-wall multigrid, if this is one.
    pub(super) fn domain_wall_multigrid(&mut self) -> Option<&mut super::DwfMultigridSetup> {
        match self {
            Preconditioner::DomainWallMultigrid(setup) => Some(&mut **setup),
            _ => None,
        }
    }

    pub fn multigrid(setup: MultigridSetup) -> Self {
        Preconditioner::Multigrid(Box::new(setup))
    }

    pub fn chebyshev(steps: usize, ratio: f64) -> Self {
        Preconditioner::Chebyshev {
            steps,
            ratio,
            hi: None,
        }
    }
}

/// (A†A)⁻¹ b by CG with the Chebyshev polynomial of A†A as preconditioner. `again` is a second
/// instance of A, for the polynomial; `hi` is estimated when `fresh` or not known yet.
pub(super) fn chebyshev_cg<V: Vector, A: LinearOp<V>>(
    a: &mut dyn LinearOp<V>,
    again: A,
    (steps, ratio, hi): (usize, f64, &mut Option<f64>),
    fresh: bool,
    x: &mut V,
    b: &V,
    stop: Stop,
) -> Result<SolveInfo, SolveError> {
    let mut normal = Normal::new(again, b);
    let top = match *hi {
        Some(top) if !fresh => top,
        _ => {
            let mut start = b.zeros_like();
            start.copy_from(b);
            // The links move during a trajectory: a wider margin than for one configuration.
            let top = 1.3 * largest_magnitude(&mut normal, &mut start, 20);
            *hi = Some(top);
            top
        }
    };
    let mut m = Chebyshev::new(normal, steps, top / ratio, top, b);
    NormalSolver::Cg.solve(a, Pre::Normal(&mut m), x, b, stop)
}

/// A + σ.
pub(super) struct Shifted<'a, V> {
    pub a: &'a mut dyn LinearFn<V>,
    pub shift: f64,
}

impl<V: Vector> LinearFn<V> for Shifted<'_, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        self.a.mult(out, inp);
        out.axpy(&vec![C64::new(self.shift, 0.0); inp.num_vectors()], inp);
    }
}
