//! The multigrid of domain-wall fermions in the solves of HMC, the same on every backend:
//! (D†D)⁻¹ b as two solves, D† w = b and then D x = w, both on the even sites with the one
//! cycle M of Ã, repeated on the residual of D†D x = b until it is below the tolerance. D x = w is
//! GCR on Ã with M. D† w = b is GCR on K† (K = C_e⁻¹ S) with C_e† Γ5 M Γ5
//! (`fermion::adjoint_by_gamma5`): for Möbius fermions D† Γ5 D⁻¹ Γ5 = Γ5 (1 − c [Y, W] D⁻¹) Γ5, so
//! the multigrid of D serves D† without a cycle or a coarse operator of its own. Along a
//! trajectory the test vectors y are kept and P and the coarse operators are made again for the
//! links of every solve, and y itself is improved (the bootstrap, from the y of before) when the
//! pseudofermions are drawn and after every `refresh_every` force solves.
//!
//! With `through_d` (`MultiGrid_HMC.dagger_solve : Through_D`, the default where B5 is
//! invertible and |c| ≤ |b|) the solves with D† are instead one solve with D each: for Möbius
//! fermions with constant b, c, Γ5 D† Γ5 = B5 D B5⁻¹ with B5 = b − cY, which acts within a site,
//! so D⁻† = Γ5 B5 D⁻¹ B5⁻¹ Γ5 on all sites and on the even sites alike (the note, Sec. IV.A).
//!
//! With Neff's α (`DwfMultigridSetup::alpha`) the solves with D are those of D^(α) = D Q in the
//! left form, Ã_L^(α), as in the propagator runs, and x = Q x^(α): the setup, P and the coarse
//! operators are those of D, and only the smoother has a range of its own. The solves with D†
//! stay as they are: D^(α)† = Q D†, so α would only scale their right-hand side.
//!
//! With `rebuild_growth` the multigrid is a cache instead: P and the coarse parts of M (the
//! coarse operators, the inverses of their blocks, the levels below the coarse lattice, the tops
//! of the smoothers) are kept from solve to solve and the cycles made from them for the new
//! links, the smoother and GCR working with the operators of the new links; they are made again
//! when the vectors change (a bootstrap) or when the GCR iterations per solve on the even sites
//! have grown to `rebuild_growth` times the fewest since the last rebuild, and then after a bootstrap
//! of y for the links of now, or when a solve on the even sites did not converge. GCR ends where
//! it stalls (`solver::gcr::STALL_WINDOW`) instead of at its limit of iterations, and takes its
//! first step in full where the source is near the lowest modes (`FULL_STEP_ABOVE`). Where the sweeps
//! do not converge, or one of them does not lower the residual, the solve is done again after a
//! bootstrap, twice; then CG finishes it, or with `MultiGrid_HMC.if_failure : Stop` the run ends.
//!
//! The even-odd Ratio action solves K†K on the even sites, K = T_ee⁻¹ Ŝ (the left
//! `SchurFactor`): K⁻† r = T_ee† Ŝ⁻† r and K⁻¹ w = Ŝ⁻¹ T_ee w, where Ŝ⁻¹ u is the even part of
//! the solution of D x = (u, 0) and Ŝ⁻† that of D† (`normal_solve_half`), the same two solves.
//!
//! All of that is written once, here (`with_solves`, `Solves`); a backend supplies its fields,
//! the test vectors, P and the coarse parts, and the cycles made of them
//! (`solver::preconditioner::multigrid::MdwfBackend`: `OnCpu`, and on the device `OnDevice`),
//! as it does for the propagator runs.

use super::fermion_action::Psi;
use super::HalfPsi;
use crate::fermion::{
    adjoint_by_gamma5, adjoint_by_gamma5_even, Dagger, EoForm, EvenOdd, Mdwf, PvRatio, SchurFactor,
    SplitParity,
};
use crate::field::linear::Watched;
use crate::kernel::GammaRepre;
use crate::solver::gcr::{FULL_STEP_ABOVE, STALL_FACTOR, STALL_WINDOW};
use crate::solver::preconditioner::multigrid::{
    Cycles, FactorSolve, MdwfBackend, MdwfMultigridSettings, OnCpu, SetupStage,
};
use crate::solver::{refine_normal, Fgmres, Gcr, SolveError, SolveInfo, Solver, Stop};
use crate::{Lattice, LinearFn, LinearOp, Parity, Vector, C64};
use std::any::Any;
use std::error::Error;
use std::sync::Arc;

/// Which solve of the trajectory a multigrid solve is: it decides when the test vectors are
/// improved.
#[derive(Clone, Copy, Debug)]
pub struct SolveKind {
    /// The first solve since the pseudofermions were drawn: a bootstrap is due.
    pub fresh: bool,
    /// A solve for the force: it counts towards `refresh_every`.
    pub force: bool,
}

/// The setup of the multigrid of an action and what it keeps along a trajectory.
pub struct DwfMultigridSetup {
    /// What the parameter file asks of the multigrid, as the propagator runs take it.
    pub mg: MdwfMultigridSettings,
    /// The Krylov solver of each solve on the even sites: GCR keeping `directions` directions,
    /// or with `fgmres` FGMRES restarted after `directions` steps; and when it stops.
    pub directions: usize,
    pub inner: Stop,
    pub(crate) fgmres: bool,
    /// `inner`'s tolerance follows what each sweep needs instead (`tolerance_for`), so that one
    /// sweep suffices where it can. What a first sweep leaves of D† would come back in the next as
    /// a source of the solve with D that D⁻† has enlarged at the lowest modes, where GCR stalls.
    pub(crate) inner_by_need: bool,
    /// The bootstrap is run again after this many force solves since the last one, whatever made
    /// that (the pseudofermions drawn, a rebuild, a stall); 0: only when they are needed.
    pub(crate) refresh_every: usize,
    /// Keep P and the coarse parts from solve to solve and make them again, after a bootstrap of
    /// the vectors, when the GCR iterations per solve on the even sites have grown to this many
    /// times the fewest since the last rebuild (module documentation); 0: make them for every solve.
    pub(crate) rebuild_growth: f64,
    /// The solves with D† by one solve with D, D⁻† = Γ5 B5 D⁻¹ B5⁻¹ Γ5 (constant b, c); false:
    /// GCR with Γ5 M Γ5; `None` (the default): through D where B5 is invertible.
    pub(crate) through_d: Option<bool>,
    /// Neff's α of the solves with D: D^(α) in the left form, the setup that of D; 1 (the
    /// default): D in the right form.
    pub alpha: f64,
    /// Where the multigrid fails even after its bootstraps, the run ends; false (the default):
    /// CG finishes the solve.
    pub(crate) stop_on_failure: bool,
    /// The trajectory and the action, for the messages, and the solves since it was set (`at`).
    place: String,
    solves: usize,
    /// Keep a record of every solve for the log (`take_records`).
    pub(crate) detail: bool,
    /// Solves that stall still to be tested (`RUTTICE_STALL_TEST`).
    stall_tests: usize,
    records: Vec<SolveRecord>,
    /// |A M b|²/|b|² of the last GCR that stalled (`Gcr::first_cycle`).
    first_cycle: Option<f64>,
    /// What the backend keeps between the solves: the test vectors, and P with the coarse parts.
    vectors: Option<Box<dyn Any>>,
    parts: Option<Box<dyn Any>>,
    since: usize,
    /// The fewest GCR iterations per solve on the even sites since the last rebuild, and whether the next
    /// solve rebuilds.
    baseline: Option<f64>,
    rebuild_due: bool,
    /// The next rebuild follows a stalled solve: its bootstrap does at least one round, whatever
    /// the gain (`BootstrapParams::min_rounds`).
    after_stall: bool,
    /// Rebuilds of P and the coarse parts for new links, and solves that reused them.
    pub(crate) rebuilds: usize,
    pub(crate) reuses: usize,
    /// Solves that CG had to finish (`solve::cg_after_multigrid`).
    pub(crate) finished_by_cg: usize,
    /// Full setups, bootstraps from the vectors of before, and solves on the even sites so far.
    pub setups: usize,
    pub(crate) refreshes: usize,
    pub inner_solves: usize,
    /// Seconds so far: of the setups and bootstraps; of making P and the coarse parts again for
    /// new links; of the solves on the even sites (the cycles' applications included).
    pub seconds: Seconds,
}

/// Where the time of the multigrid went (`DwfMultigridSetup::seconds`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Seconds {
    pub setup: f64,
    pub rebuild: f64,
    pub solve: f64,
}

impl DwfMultigridSetup {
    pub fn new(mg: MdwfMultigridSettings, inner: Stop) -> Self {
        Self {
            mg,
            directions: 8,
            inner,
            fgmres: false,
            inner_by_need: false,
            refresh_every: 0,
            rebuild_growth: 0.0,
            through_d: None,
            alpha: 1.0,
            stop_on_failure: false,
            place: String::new(),
            solves: 0,
            detail: false,
            stall_tests: crate::diag::stall_tests(),
            records: Vec::new(),
            first_cycle: None,
            vectors: None,
            parts: None,
            since: 0,
            baseline: None,
            rebuild_due: false,
            after_stall: false,
            rebuilds: 0,
            reuses: 0,
            finished_by_cg: 0,
            setups: 0,
            refreshes: 0,
            inner_solves: 0,
            seconds: Seconds::default(),
        }
    }

    /// The solves from now on belong to `place` ("trajectory 104, Action_F_1") and are counted
    /// from 1.
    pub(crate) fn at(&mut self, place: String) {
        self.place = place;
        self.solves = 0;
        self.records.clear();
    }

    /// The trajectory is over. The first solve of the next one makes P and the coarse parts anew,
    /// so the heat bath and the measurements between them have the room of the present ones.
    pub(crate) fn end_trajectory(&mut self) {
        self.parts = None;
        self.rebuild_due = true;
    }

    /// The solves since the last call, with `detail`.
    pub(crate) fn take_records(&mut self) -> Vec<SolveRecord> {
        std::mem::take(&mut self.records)
    }

    /// Why the next solve makes P and the coarse parts, for the log.
    fn reason(&self, fresh: bool) -> &'static str {
        match (self.after_stall, fresh, self.rebuild_due) {
            (true, _, _) => "after a stall",
            (_, true, _) => "new pseudofermions",
            (_, _, true) => "GCR slowed down",
            _ if self.due(false) => "refresh_interval",
            _ => "made for every solve",
        }
    }

    /// The solve at work, for a message: "trajectory 104, Action_F_1, multigrid solve 17".
    pub(crate) fn solve_at_work(&self) -> String {
        match self.place.as_str() {
            "" => format!("multigrid solve {}", self.solves),
            place => format!("{place}, multigrid solve {}", self.solves),
        }
    }

    /// A bootstrap is due: the first solve since the pseudofermions were drawn, or
    /// `refresh_every` force solves since the last.
    fn due(&self, fresh: bool) -> bool {
        fresh || (self.refresh_every > 0 && self.since >= self.refresh_every)
    }

    /// After a solve with the cache: the iterations per solve on the even sites are compared with
    /// the fewest since the parts were made. The first solve alone is no measure: at the start of
    /// a trajectory it has no solutions for its guess (`Chrono`) and takes many more than the next.
    /// A solve that did not `converge` with the parts of before asks for a rebuild too: where GCR
    /// stalls it ends after few iterations, and their number does not tell. One that did not converge
    /// with the parts just made (the last retry, which CG finishes) asks for them again as well.
    fn after_solve(&mut self, reused: bool, per_solve: f64, converged: bool) {
        match reused {
            false => {
                self.baseline = converged.then_some(per_solve);
                self.rebuild_due = !converged;
                self.after_stall = !converged;
            }
            true => {
                let fewest = self.baseline.map_or(per_solve, |b| b.min(per_solve));
                self.rebuild_due = !converged || per_solve > self.rebuild_growth * fewest;
                self.baseline = Some(fewest);
                self.after_stall = !converged;
            }
        }
    }
}

/// One solve of D†D by the multigrid, for the log.
#[derive(Clone, Debug)]
pub(crate) struct SolveRecord {
    /// Counted from 1 in the trajectory; an attempt after a stall has the number of the solve.
    pub(crate) number: usize,
    /// Why P and the coarse parts were made, and the seconds of that; `None`: reused.
    pub(crate) made: Option<(&'static str, f64)>,
    /// Seconds of the solves on the even sites.
    pub(crate) seconds: f64,
    pub(crate) krylov: Vec<KrylovRecord>,
}

/// One solve on the even sites, for the log.
#[derive(Clone, Debug)]
pub(crate) struct KrylovRecord {
    pub(crate) converged: bool,
    pub(crate) iterations: usize,
    /// The largest |r|²/|b|² before every step.
    pub(crate) residuals: Vec<f64>,
    /// The mean iterations of the coarse solves with D and with Pauli-Villars.
    pub(crate) coarse: [f64; 2],
}

/// Where the solves of a sweep stop when |r|² of D†D has to fall by `needed`: a hundred times
/// below, but not below 1e-20, near what double precision can reach.
fn tolerance_for(needed: f64) -> f64 {
    (0.01 * needed).clamp(1e-20, 1e-2)
}

/// The solver on the even sites.
enum Krylov<H> {
    Gcr(Gcr<H>),
    Fgmres(Fgmres<H>),
}

/// `Krylov`, its steps kept for the log with `keep`.
struct Recorded<H> {
    solver: Krylov<H>,
    keep: bool,
    residuals: Vec<f64>,
}

impl<H: Vector> Solver<H> for Recorded<H> {
    fn solve(
        &mut self,
        a: &mut dyn LinearFn<H>,
        m: Option<&mut dyn LinearFn<H>>,
        x: &mut H,
        b: &H,
    ) -> Result<SolveInfo, SolveError> {
        self.residuals.clear();
        let (keep, residuals) = (self.keep, &mut self.residuals);
        let step = |_: usize, relative: &[f64]| {
            if keep {
                residuals.push(relative.iter().fold(0.0_f64, |m, r| m.max(*r)));
            }
        };
        let mut a = Watched { a, step };
        match &mut self.solver {
            Krylov::Gcr(s) => s.solve(&mut a, m, x, b),
            Krylov::Fgmres(s) => s.solve(&mut a, m, x, b),
        }
    }
}

/// The sweeps of a solve, over the solves on the even sites (`two_solves`, `two_solves_half`).
type Run<'r, V, H> = dyn FnMut(&mut dyn EvenSolves<V, H>) -> Result<SolveInfo, SolveError> + 'r;

/// What the setup kept for a backend, if it is of the type `T`.
fn take_kept<T: 'static>(kept: &mut Option<Box<dyn Any>>) -> Option<T> {
    kept.take().and_then(|k| k.downcast().ok()).map(|k| *k)
}

/// `run` with the solves on the even sites of `setup`'s multigrid for the current links of
/// `ops`, and the bookkeeping of the setup; the iterations of the result are the GCR iterations,
/// those of the attempts that stalled included.
pub(crate) fn with_solves<B: MdwfBackend + 'static>(
    backend: &B,
    ops: (&B::Op, &B::Op),
    setup: &mut DwfMultigridSetup,
    kind: SolveKind,
    lat: &Arc<Lattice>,
    mut run: impl FnMut(&mut dyn EvenSolves<B::Field, B::Half>) -> Result<SolveInfo, SolveError>,
) -> Result<SolveInfo, SolveError> {
    let mut attempt = |setup: &mut DwfMultigridSetup, kind| {
        solves_once(backend, ops, setup, kind, lat, &mut run)
            .unwrap_or_else(|e| panic!("the multigrid of HMC failed: {e}"))
    };
    setup.solves += 1;
    let mut result = attempt(setup, kind);
    let mut stalled = 0;
    // When the sweeps stall: the test vectors improved by a bootstrap for the links of now, and P
    // and the coarse parts made of them (a rebuild bootstraps first), twice. Each goes on from the
    // solution so far (`run` starts from it).
    for (what, fresh) in [("a bootstrap", kind.fresh), ("another bootstrap", true)] {
        let Err(SolveError::NotConverged(info)) = &result else {
            break;
        };
        crate::notice::info(format_args!(
            "{}: the multigrid did not converge (|r|^2/|b|^2 {:.1e}), again with {what}{}",
            setup.solve_at_work(),
            info.residual_sqr.iter().fold(0.0_f64, |m, r| m.max(*r)),
            near_the_low_modes(setup.first_cycle)
        ));
        stalled += info.iterations;
        setup.rebuild_due = true;
        setup.after_stall = true;
        // The same solve: a force solve counts once towards `refresh_every`, from the bootstrap
        // of the retry (which sets the count to 0).
        result = attempt(setup, SolveKind { fresh, ..kind });
    }
    if let Ok(info) | Err(SolveError::NotConverged(info)) = &mut result {
        info.iterations += stalled;
    }
    result
}

/// What the first cycle of a stalled GCR says of its source (`Gcr::first_cycle`), for a message.
fn near_the_low_modes(first_cycle: Option<f64>) -> String {
    match first_cycle.filter(|n| *n > 10.0) {
        Some(n) => format!(
            "; GCR stalled on a source near the lowest modes (|A M b|^2/|b|^2 = {n:.0}), which a \
             smaller MultiGrid_HMC.convergence_criterion_squared_inner can avoid"
        ),
        None => String::new(),
    }
}

/// One attempt of `with_solves`.
fn solves_once<B: MdwfBackend + 'static>(
    backend: &B,
    (d, pv): (&B::Op, &B::Op),
    setup: &mut DwfMultigridSetup,
    SolveKind { fresh, force }: SolveKind,
    lat: &Arc<Lattice>,
    run: &mut Run<'_, B::Field, B::Half>,
) -> Result<Result<SolveInfo, SolveError>, Box<dyn Error>> {
    let start = std::time::Instant::now();
    let caching = setup.rebuild_growth > 0.0;
    // A rebuild improves the vectors first: P made of the kept y for links that have moved
    // away from those y was made for is worse than the P kept.
    let due = setup.due(fresh) || setup.rebuild_due;
    let mut kept_vectors: Option<B::Vectors> = take_kept(&mut setup.vectors);
    let kept_parts: Option<B::Parts> = take_kept(&mut setup.parts);
    let reuse = caching && kept_parts.is_some() && !setup.rebuild_due && !due;
    let reason = setup.reason(fresh);
    let d_alpha = match setup.alpha != 1.0 {
        true => Some(B::with_alpha(d, setup.alpha)?),
        false => None,
    };
    // The cycles of Ã and, with Neff's α, of Ã_L^(α).
    let mut outers = vec![(d, pv, EoForm::Right)];
    if let Some(a) = &d_alpha {
        outers.push((a, pv, EoForm::Left));
    }
    let parts = match kept_parts.filter(|_| reuse) {
        Some(parts) => {
            setup.reuses += 1;
            parts
        }
        None => {
            match (&kept_vectors, due) {
                (None, _) => setup.setups += 1,
                (Some(_), true) => setup.refreshes += 1,
                (Some(_), false) => {}
            }
            let before = kept_vectors.take();
            let testing = setup.stall_tests > 0;
            let place = setup.solve_at_work();
            let quiet = &mut |stage: SetupStage<'_>| {
                if testing {
                    print_stage(&place, stage);
                }
            };
            let mut mg = setup.mg;
            let b = &mut mg.bootstrap;
            // From the vectors of before the probe may end the bootstrap at once: the rounds a
            // setup from the filtered vectors must do are not needed.
            if before.is_some() {
                b.min_rounds = 0;
            }
            // After a stall the probe could end the bootstrap at once on vectors that gave it,
            // and with no rounds the retry would make the same P again.
            if setup.after_stall {
                b.min_rounds = b.min_rounds.max(1);
                b.rounds = b.rounds.max(1);
            }
            let (vectors, parts, vector_seconds) =
                backend.rebuild((d, pv), &outers, lat, &mg, before, due, None, quiet)?;
            // The vectors count as the setup, P and the coarse parts as the rebuild.
            setup.seconds.setup += vector_seconds;
            setup.seconds.rebuild += start.elapsed().as_secs_f64() - vector_seconds;
            if due {
                setup.since = 0;
            }
            setup.rebuilds += 1;
            // Consumed; with the cache `after_solve` decides the next one.
            setup.rebuild_due = false;
            setup.after_stall = false;
            kept_vectors = Some(vectors);
            parts
        }
    };
    if force {
        setup.since += 1;
    }
    let made = (!reuse).then(|| (reason, start.elapsed().as_secs_f64()));
    let start = std::time::Instant::now();
    let failed;
    let (inner, count, unconverged, records, first_cycle, mut result) = {
        let cycles = backend.cycles((d, pv), &outers, lat, &setup.mg, &parts)?;
        if let (true, Some(steps)) = (setup.detail, cycles.coarse_steps()) {
            steps.record();
        }
        let (even, odd) = backend.halves(d, lat);
        let mut solves = Solves::<B> {
            backend,
            d,
            pv,
            d_alpha: d_alpha.as_ref(),
            b5: match setup.through_d {
                Some(true) => Some(B::b5_of(d)?.ok_or("Through_D needs B5 = b − cY invertible")?),
                Some(false) => None,
                None => B::b5_of(d)?,
            },
            even,
            odd,
            krylov: Recorded {
                keep: setup.detail,
                residuals: Vec::new(),
                solver: match setup.fgmres {
                    // As many steps in all as GCR, rounded up to whole cycles of `directions`: the
                    // first cycle and `max_restarts` more.
                    true => Krylov::Fgmres(Fgmres::new(Stop {
                        max_iterations: setup.directions,
                        max_restarts: setup
                            .inner
                            .max_iterations
                            .div_ceil(setup.directions.max(1))
                            .max(1)
                            - 1,
                        ..setup.inner
                    })),
                    false => Krylov::Gcr(
                        Gcr::new(setup.inner, setup.directions)
                            .stalling(STALL_WINDOW, STALL_FACTOR)
                            .full_first_step(FULL_STEP_ABOVE),
                    ),
                },
            },
            cycles,
            inner: 0,
            count: 0,
            unconverged: 0,
            records: Vec::new(),
            first_cycle: None,
            by_need: setup.inner_by_need,
            testing: setup.stall_tests > 0,
            failed: None,
        };
        let result = run(&mut solves);
        failed = solves.failed.take();
        (
            solves.inner,
            solves.count,
            solves.unconverged,
            solves.records,
            solves.first_cycle,
            result,
        )
    };
    setup.first_cycle = first_cycle;
    let mut parts = Some(parts);
    if let Some((source, tolerance)) = failed {
        setup.stall_tests -= 1;
        let kept = kept_vectors.take().expect("made above");
        let parts = parts.take().expect("made above");
        kept_vectors = Some(stall_test(
            backend,
            &outers,
            lat,
            setup,
            (kept, parts),
            (&source, tolerance),
        )?);
    }
    if setup.detail {
        setup.records.push(SolveRecord {
            number: setup.solves,
            made,
            seconds: start.elapsed().as_secs_f64(),
            krylov: records,
        });
    }
    setup.inner_solves += count;
    setup.seconds.solve += start.elapsed().as_secs_f64();
    if caching {
        // Rebuild for the next solve once the iterations per solve have grown.
        setup.after_solve(reuse, inner as f64 / count.max(1) as f64, unconverged == 0);
        setup.rebuild_due |= parts.is_none();
        setup.parts = parts.map(|p| Box::new(p) as Box<dyn Any>);
    }
    setup.vectors = kept_vectors.map(|v| Box::new(v) as Box<dyn Any>);
    // The sweeps count no iterations of their own: those of the solve are GCR's, stalled or not.
    if let Ok(info) | Err(SolveError::NotConverged(info)) = &mut result {
        info.iterations = inner;
    }
    Ok(result)
}

/// `RUTTICE_STALL_TEST`: what the rounds of a bootstrap found.
fn print_stage(place: &str, stage: SetupStage<'_>) {
    match stage {
        SetupStage::Round { round, lowest } => {
            eprintln!("STALL {place}: round {} lowest {lowest:.3e}", round + 1)
        }
        SetupStage::Ended { round, probe } => eprintln!(
            "STALL {place}: ended before round {}, lowest {:.3e} probed {:.3e} left {:.3e}",
            round + 1,
            probe.lowest,
            probe.probed,
            probe.left
        ),
        _ => {}
    }
}

/// `RUTTICE_STALL_TEST`: the even-site solve with the source r that stalled, again with one thing
/// changed at a time. First on the parts of the stall: the Krylov space, the coarse solves, the
/// smoother, the form of the operator, a random source. Then on other test vectors for the links of now: those of
/// a full setup, and those of the stall after one and two more rounds, which are given back.
fn stall_test<B: MdwfBackend>(
    backend: &B,
    outers: &[(&B::Op, &B::Op, EoForm)],
    lat: &Arc<Lattice>,
    setup: &DwfMultigridSetup,
    (vectors, parts): (B::Vectors, B::Parts),
    (source, tolerance): (&B::Half, f64),
) -> Result<B::Vectors, Box<dyn Error>> {
    let place = setup.solve_at_work();
    eprintln!("STALL {place}: tolerance {tolerance:.2e}");
    let plain = (outers[0].0, outers[0].1);
    let last = outers.len() - 1;
    let settings = setup.mg;
    let k = setup.directions;
    // One solve: of the outer operator `which`, at most 60 steps, the stall not looked for unless `stops`.
    let solve = |name: &str,
                 mg: &MdwfMultigridSettings,
                 parts: &B::Parts,
                 which: usize,
                 (k, stops): (usize, bool),
                 r: &B::Half|
     -> Result<(), Box<dyn Error>> {
        let start = std::time::Instant::now();
        let cycles = backend.cycles(plain, outers, lat, mg, parts)?;
        let steps = cycles.coarse_steps();
        if let Some(s) = &steps {
            s.record();
        }
        let (even, odd) = backend.halves(plain.0, lat);
        let (a, b, form) = outers[which];
        let mut a = PvRatio::new(a, b, form, &even, &odd).release_all();
        let (mut rhs, mut y) = (r.zeros_like(), r.zeros_like());
        a.right_hand_side_even(&mut rhs, r);
        let gcr = Gcr::new(Stop::simple(tolerance, 60), k).full_first_step(FULL_STEP_ABOVE);
        let gcr = match stops {
            true => gcr.stalling(STALL_WINDOW, STALL_FACTOR),
            false => gcr,
        };
        let mut krylov = Recorded {
            solver: Krylov::Gcr(gcr),
            keep: true,
            residuals: Vec::new(),
        };
        let mut m = cycles.cycle(which);
        let info = krylov.solve(&mut a, Some(m.as_mut()), &mut y, &rhs);
        drop(m);
        let its = match &info {
            Ok(i) | Err(SolveError::NotConverged(i)) => i.iterations,
            Err(e) => return Err(format!("{e:?}").into()),
        };
        let first = match &krylov.solver {
            Krylov::Gcr(g) => g.first_cycle,
            _ => 0.0,
        };
        let coarse = steps.map_or(Vec::new(), |s| s.take());
        let numbers = |factor: &str| -> Vec<usize> {
            (coarse.iter().filter(|c| c.factor == factor))
                .map(|c| c.steps.last().map_or(0, |s| s.0))
                .collect()
        };
        let history: Vec<String> = krylov
            .residuals
            .iter()
            .map(|r| format!("{r:.1e}"))
            .collect();
        eprintln!(
            "STALL {place} | {name} | {its} its {} | first {first:.1} | {:.1} s\n  r2 {}\n  coarse D {:?}\n  coarse PV {:?}",
            if info.is_ok() { "ok" } else { "NOT CONVERGED" },
            start.elapsed().as_secs_f64(),
            history.join(" "),
            numbers("D"),
            numbers("PV")
        );
        Ok(())
    };
    let with = |change: &dyn Fn(&mut crate::solver::preconditioner::multigrid::PvEoParams)| {
        let mut mg = settings;
        change(&mut mg.cycle);
        mg
    };
    // A source with less of the low modes: Ã Ã r.
    let far = {
        let (even, odd) = backend.halves(plain.0, lat);
        let mut a = PvRatio::new(plain.0, plain.1, EoForm::Right, &even, &odd).release_all();
        let (mut one, mut two) = (source.zeros_like(), source.zeros_like());
        a.mult(&mut one, source);
        a.mult(&mut two, &one);
        two
    };
    let on = |name: &str, parts: &B::Parts| -> Result<(), Box<dyn Error>> {
        let s = |what: &str| format!("{name}, {what}");
        solve(
            &s("as it stalled"),
            &settings,
            parts,
            last,
            (k, true),
            source,
        )?;
        solve(
            &s("no stall rule"),
            &settings,
            parts,
            last,
            (k, false),
            source,
        )?;
        solve(
            &s("right form, alpha 1"),
            &settings,
            parts,
            0,
            (k, false),
            source,
        )?;
        solve(&s("source A A r"), &settings, parts, last, (k, false), &far)?;
        solve(&s("GCR(4)"), &settings, parts, last, (4, false), source)
    };
    on("old parts", &parts)?;
    let tight_pv = with(&|c| c.pv_tolerance_sqr = 1e-6);
    let tight_d = with(&|c| c.coarse_tolerance_sqr = 1e-6);
    let less_eps = with(&|c| c.pv_solver = FactorSolve::Regularized { eps: 1e-5 });
    let more_eps = with(&|c| c.pv_solver = FactorSolve::Regularized { eps: 1e-2 });
    let smoother = with(&|c| c.chebyshev_steps = 16);
    for (name, mg) in [
        ("old parts, PV to 1e-6", &tight_pv),
        ("old parts, D to 1e-6", &tight_d),
        ("old parts, eps 1e-5", &less_eps),
        ("old parts, eps 1e-2", &more_eps),
        ("old parts, Chebyshev 16", &smoother),
    ] {
        solve(name, mg, &parts, last, (k, false), source)?;
    }
    drop(parts);
    let report = &mut |stage: SetupStage<'_>| print_stage(&place, stage);
    let (fresh, parts, _) =
        backend.rebuild(plain, outers, lat, &settings, None, true, None, report)?;
    drop(fresh);
    on("full setup", &parts)?;
    drop(parts);
    let mut vectors = vectors;
    let mut one_round = settings;
    one_round.bootstrap.min_rounds = 1;
    one_round.bootstrap.rounds = 1;
    for rounds in 1..=2 {
        let (v, parts, _) = backend.rebuild(
            plain,
            outers,
            lat,
            &one_round,
            Some(vectors),
            true,
            None,
            report,
        )?;
        vectors = v;
        on(&format!("{rounds} more rounds"), &parts)?;
    }
    Ok(vectors)
}

/// The solves on the even sites of one solve of D†D, with the cycles of the backend.
struct Solves<'a, B: MdwfBackend> {
    backend: &'a B,
    d: &'a B::Op,
    pv: &'a B::Op,
    d_alpha: Option<&'a B::Op>,
    /// With `through_d`: D† through D, Γ5 D† Γ5 = B5 D B5⁻¹.
    b5: Option<B::Op>,
    even: B::Half,
    odd: B::Half,
    krylov: Recorded<B::Half>,
    cycles: Box<dyn Cycles<B::Half> + 'a>,
    /// GCR iterations and solves so far, and those of the solves that did not converge.
    inner: usize,
    count: usize,
    unconverged: usize,
    /// The solves so far, for the log, and `Gcr::first_cycle` of the last that stalled.
    records: Vec<KrylovRecord>,
    first_cycle: Option<f64>,
    /// `DwfMultigridSetup::inner_by_need`.
    by_need: bool,
    /// `RUTTICE_STALL_TEST`: the first solve that stalled, its source r and |r|²/|b|² to stop at.
    testing: bool,
    failed: Option<(B::Half, f64)>,
}

impl<B: MdwfBackend> Solves<'_, B> {
    /// `out = B5⁻¹ Γ5 inp` (`inverse`) or `out = Γ5 B5 inp` on fields of the whole lattice, parity
    /// by parity: Γ5 and B5 act within a site.
    fn site_b5(&self, b5: &B::Op, out: &mut B::Field, inp: &B::Field, inverse: bool) {
        let split = self.backend.split();
        let mut work = b5.even_odd_work();
        for parity in [Parity::Even, Parity::Odd] {
            let mut h = split.half_like(inp, parity);
            split.extract(&mut h, inp, parity);
            let mut g = h.zeros_like();
            match inverse {
                true => {
                    B::gamma5(self.d, &mut g, &h);
                    b5.diag_inv(&mut work, &mut h, &g, parity, Dagger::No);
                }
                false => {
                    b5.diag(&mut work, &mut g, &h, parity, Dagger::No);
                    B::gamma5(self.d, &mut h, &g);
                }
            }
            split.insert(out, &h);
        }
    }

    fn counted(&mut self, info: Result<SolveInfo, SolveError>) -> Result<(), SolveError> {
        self.unconverged += usize::from(info.is_err());
        if let Krylov::Gcr(gcr) = &self.krylov.solver {
            if gcr.stalled {
                self.first_cycle = Some(gcr.first_cycle);
            }
        }
        if self.krylov.keep {
            let coarse = self.cycles.coarse_steps().map_or(Vec::new(), |c| c.take());
            let mean = |factor: &str| {
                let n: Vec<usize> = (coarse.iter().filter(|c| c.factor == factor))
                    .map(|c| c.steps.last().map_or(0, |s| s.0))
                    .collect();
                n.iter().sum::<usize>() as f64 / n.len().max(1) as f64
            };
            self.records.push(KrylovRecord {
                converged: info.is_ok(),
                iterations: match &info {
                    Ok(i) | Err(SolveError::NotConverged(i)) => i.iterations,
                    Err(_) => 0,
                },
                residuals: std::mem::take(&mut self.krylov.residuals),
                coarse: [mean("D"), mean("PV")],
            });
        }
        self.inner += match info {
            Ok(i) | Err(SolveError::NotConverged(i)) => i.iterations,
            Err(e) => return Err(e),
        };
        self.count += 1;
        Ok(())
    }
}

impl<B: MdwfBackend> EvenSolves<B::Field, B::Half> for Solves<'_, B> {
    fn aim(&mut self, needed: f64) {
        if self.by_need {
            let stop = match &mut self.krylov.solver {
                Krylov::Gcr(s) => &mut s.stop,
                Krylov::Fgmres(s) => &mut s.stop,
            };
            stop.tolerance_sqr = tolerance_for(needed);
        }
    }

    /// D e = r through Ã and M, or with Neff's α through Ã_L^(α) and its M: e = Q e^(α).
    fn forward(&mut self, e: &mut B::Field, r: &B::Field) -> Result<(), SolveError> {
        let (d, form) = match self.d_alpha {
            Some(d) => (d, EoForm::Left),
            None => (self.d, EoForm::Right),
        };
        let split = self.backend.split();
        let mut a = PvRatio::new(d, self.pv, form, &self.even, &self.odd).release_all();
        let mut rhs = self.even.zeros_with(r.num_vectors());
        a.right_hand_side(split, &mut rhs, r);
        let mut y = rhs.zeros_like();
        let mut m = self.cycles.cycle(usize::from(self.d_alpha.is_some()));
        let info = self.krylov.solve(&mut a, Some(m.as_mut()), &mut y, &rhs);
        drop(m);
        match self.d_alpha {
            Some(d) => {
                let mut x = e.zeros_like();
                a.solution(split, &mut x, &y, r);
                B::mult_q(d, e, &x);
            }
            None => a.solution(split, e, &y, r),
        }
        self.counted(info)
    }

    /// D† e = r with Γ5 M Γ5 (`adjoint_by_gamma5`), or with `through_d` by one solve
    /// with D, e = Γ5 B5 D⁻¹ B5⁻¹ Γ5 r.
    fn adjoint(&mut self, e: &mut B::Field, r: &B::Field) -> Result<(), SolveError> {
        if let Some(b5) = self.b5.take() {
            let mut src = r.zeros_like();
            self.site_b5(&b5, &mut src, r, true);
            let done = self.forward(e, &src);
            if done.is_ok() {
                src.copy_from(e);
                self.site_b5(&b5, e, &src, false);
            }
            self.b5 = Some(b5);
            return done;
        }
        let mut m = self.cycles.cycle(0);
        let d = self.d;
        let gamma5 = |out: &mut B::Half, inp: &B::Half| B::gamma5(d, out, inp);
        let info = adjoint_by_gamma5(
            (self.d, self.pv),
            self.backend.split(),
            &gamma5,
            m.as_mut(),
            &mut self.krylov,
            (&self.even, &self.odd),
            e,
            r,
        );
        drop(m);
        self.counted(info)
    }

    /// `forward` for an r with nothing on the odd sites, on the even sites only: e is the even
    /// part of D⁻¹ (r, 0); r is overwritten.
    fn forward_even(&mut self, e: &mut B::Half, r: &mut B::Half) -> Result<(), SolveError> {
        let (d, form) = match self.d_alpha {
            Some(d) => (d, EoForm::Left),
            None => (self.d, EoForm::Right),
        };
        let mut a = PvRatio::new(d, self.pv, form, &self.even, &self.odd).release_all();
        let source = (self.testing && self.failed.is_none()).then(|| {
            let mut c = r.zeros_like();
            c.copy_from(r);
            c
        });
        // The right-hand side in e; r, not needed after it, holds y.
        let (rhs, y) = (e, r);
        crate::fit(rhs, y);
        a.right_hand_side_even(rhs, y);
        y.set_zero();
        let mut m = self.cycles.cycle(usize::from(self.d_alpha.is_some()));
        let info = self.krylov.solve(&mut a, Some(m.as_mut()), y, rhs);
        drop(m);
        let e = rhs;
        match self.d_alpha {
            Some(d) => {
                let mut x = e.zeros_like();
                a.solution_even(&mut x, y);
                B::mult_q_half(d, e, &x);
            }
            None => a.solution_even(e, y),
        }
        if let (Some(source), true, Krylov::Gcr(g)) = (source, info.is_err(), &self.krylov.solver) {
            self.failed = Some((source, g.stop.tolerance_sqr));
        }
        self.counted(info)
    }

    /// `adjoint` for an r with nothing on the odd sites, on the even sites only: e is the even
    /// part of D⁻† (r, 0) (`adjoint_by_gamma5_even`, for which b′_e = r; with
    /// `through_d` one solve with D, Γ5 B5 D⁻¹ B5⁻¹ Γ5); `spare` is overwritten.
    fn adjoint_even(
        &mut self,
        e: &mut B::Half,
        r: &B::Half,
        spare: &mut B::Half,
    ) -> Result<(), SolveError> {
        // D† e = (r, 0) as e = Γ5 B5 D⁻¹ B5⁻¹ Γ5 (r, 0): Γ5 and B5 act within a site, so
        // the source stays on the even sites and one solve with D on them does it.
        if let Some(b5) = self.b5.take() {
            let even = Parity::Even;
            let mut work = b5.even_odd_work();
            crate::fit(e, r);
            crate::fit(spare, r);
            B::gamma5(self.d, e, r);
            b5.diag_inv(&mut work, spare, e, even, Dagger::No);
            let done = self.forward_even(e, spare);
            if done.is_ok() {
                b5.diag(&mut work, spare, e, even, Dagger::No);
                B::gamma5(self.d, e, spare);
            }
            self.b5 = Some(b5);
            return done;
        }
        let mut m = self.cycles.cycle(0);
        let d = self.d;
        let gamma5 = |out: &mut B::Half, inp: &B::Half| B::gamma5(d, out, inp);
        let info = adjoint_by_gamma5_even(
            (self.d, self.pv),
            &gamma5,
            m.as_mut(),
            &mut self.krylov,
            (&self.even, &self.odd),
            r,
            (e, spare),
        );
        drop(m);
        self.counted(info)
    }
}

/// The two solves on the even sites a solve of D†D is made of, for fields `V` of the whole
/// lattice: D e = r through Ã and its cycle M, D† e = r with Γ5 M Γ5; and the same for sources
/// with nothing on the odd sites, on fields `H` of the even sites alone.
pub(crate) trait EvenSolves<V, H> {
    /// The solves from now on are of a residual of D†D that must fall by the factor `needed` in
    /// |r|² (`DwfMultigridSetup::inner_by_need`).
    fn aim(&mut self, needed: f64);
    fn forward(&mut self, e: &mut V, r: &V) -> Result<(), SolveError>;
    fn adjoint(&mut self, e: &mut V, r: &V) -> Result<(), SolveError>;
    /// `r` is overwritten.
    fn forward_even(&mut self, e: &mut H, r: &mut H) -> Result<(), SolveError>;
    /// `spare` is overwritten.
    fn adjoint_even(&mut self, e: &mut H, r: &H, spare: &mut H) -> Result<(), SolveError>;
}

/// x = (D†D)⁻¹ b for `op` with the multigrid of `setup` (module documentation), on the CPU;
/// `pv` is D_PV (mass 1) on the same links, whatever the denominator of the action. `x` holds the initial guess.
pub fn normal_solve<G: GammaRepre>(
    op: &Mdwf<f64, G>,
    pv: &Mdwf<f64, G>,
    setup: &mut DwfMultigridSetup,
    kind: SolveKind,
    x: &mut Psi,
    b: &Psi,
    stop: Stop,
) -> Result<SolveInfo, SolveError> {
    let lat = b.lattice().clone();
    let backend = OnCpu::<G>::new(op);
    with_solves(&backend, (op, pv), setup, kind, &lat, |solves| {
        two_solves(op, solves, x, b, stop)
    })
}

/// z = (K†K)⁻¹ b on the even sites for K = T_ee⁻¹ Ŝ of `op` (the left `SchurFactor`, the
/// operator of the even-odd Ratio action) with the multigrid of `setup` (module
/// documentation), on the CPU. `z` holds the initial guess.
pub(crate) fn normal_solve_half<G: GammaRepre>(
    op: &Mdwf<f64, G>,
    pv: &Mdwf<f64, G>,
    setup: &mut DwfMultigridSetup,
    kind: SolveKind,
    z: &mut HalfPsi,
    b: &HalfPsi,
    stop: Stop,
) -> Result<SolveInfo, SolveError> {
    let lat = b.lattice().clone();
    let backend = OnCpu::<G>::new(op);
    with_solves(&backend, (op, pv), setup, kind, &lat, |solves| {
        two_solves_half(op, &lat, solves, z, b, stop)
    })
}

/// The factor by which |r|² still has to fall, for the residuals `left` relative to |b|².
fn needed(stop: Stop, left: &[f64]) -> f64 {
    stop.tolerance_sqr / left.iter().fold(f64::MIN_POSITIVE, |m, r| m.max(*r))
}

/// Ends the sweeps where the last one did not lower |r|²: its correction, still in `e`, is taken off
/// `x` again. The multigrid is then too poor to go on with, and the caller improves it.
/// `before` is |r|²/|b|² before that sweep.
fn undo_a_useless_sweep<V: Vector>(
    before: &mut Option<f64>,
    x: &mut V,
    e: &V,
    left: &[f64],
) -> Result<(), SolveError> {
    let now = left.iter().fold(0.0_f64, |m, r| m.max(*r));
    match before.replace(now) {
        Some(before) if now >= before => {
            x.axpy(&vec![C64::new(-1.0, 0.0); left.len()], e);
            Err(SolveError::NotConverged(SolveInfo {
                iterations: 0,
                restarts: 0,
                residual_sqr: vec![before; left.len()],
            }))
        }
        _ => Ok(()),
    }
}

/// D†D x = b by solving D† w = r and D e = w on the residual r until |r|²/|b|² is below the
/// tolerance (at most `stop.max_restarts` times).
pub(crate) fn two_solves<O: super::ForceOp, H>(
    op: &O,
    solves: &mut dyn EvenSolves<O::Field, H>,
    x: &mut O::Field,
    b: &O::Field,
    stop: Stop,
) -> Result<SolveInfo, SolveError> {
    use crate::fermion::{Bound, Variant};
    let mut d = Bound::new(op, Variant::D);
    let mut before = None;
    refine_normal(&mut d, 0.0, x, b, stop, &mut |_, x, e, r, w, left| {
        undo_a_useless_sweep(&mut before, x, e, left)?;
        solves.aim(needed(stop, left));
        solves.adjoint(w, r)?;
        solves.forward(e, w)?;
        Ok(0)
    })
}

/// The left Schur factor K of `op` with its fields made for each application (`SchurFactor`).
struct KOnDemand<'k, F, H> {
    op: &'k F,
    like: (&'k H, &'k H),
}

impl<F: crate::fermion::EvenOdd<H>, H: Vector> LinearFn<H> for KOnDemand<'_, F, H> {
    fn mult(&mut self, out: &mut H, inp: &H) {
        SchurFactor::new(self.op, EoForm::Left, self.like.0, self.like.1).mult(out, inp);
    }
}

impl<F: crate::fermion::EvenOdd<H>, H: Vector> LinearOp<H> for KOnDemand<'_, F, H> {
    fn mult_dag(&mut self, out: &mut H, inp: &H) {
        SchurFactor::new(self.op, EoForm::Left, self.like.0, self.like.1).mult_dag(out, inp);
    }
}

/// K†K z = b on the even sites, K = T_ee⁻¹ Ŝ, by w = T_ee† Ŝ⁻† r and e = Ŝ⁻¹ T_ee w on the
/// residual r, each Ŝ⁻¹ (Ŝ⁻†) the even part of a solve of D (D†) with no source on the odd
/// sites, until |r|²/|b|² is below the tolerance (at most `stop.max_restarts` times).
pub(crate) fn two_solves_half<O: super::EvenOddHalves>(
    op: &O,
    lat: &Arc<Lattice>,
    solves: &mut dyn EvenSolves<O::Field, O::Half>,
    z: &mut O::Half,
    b: &O::Half,
    stop: Stop,
) -> Result<SolveInfo, SolveError> {
    assert_eq!(b.num_vectors(), 1, "one right-hand side");
    // K for the residual between the sweeps, its fields made for each application and given
    // back after it, so that it holds nothing during the solves; a field of the odd sites for
    // its shape (on the device with no vectors, on the CPU a zero field).
    let odd = op.shape_half(lat, Parity::Odd);
    let mut k = KOnDemand {
        op,
        like: (b, &odd),
    };
    let mut work = op.even_odd_work();
    // The sources have nothing on the odd sites: the solves on the even sites alone, no field of
    // the whole lattice.
    let mut before = None;
    refine_normal(&mut k, 0.0, z, b, stop, &mut |_, x, e, r, t, left| {
        undo_a_useless_sweep(&mut before, x, e, left)?;
        solves.aim(needed(stop, left));
        // x is not needed by the two solves: set aside meanwhile (on the device, to the host).
        let back = op.set_aside(x);
        // t = Ŝ⁻† r (e as the solver's field), then T_ee T_ee† t (e as the field between), then
        // e = Ŝ⁻¹ t.
        let mut solve = || {
            solves.adjoint_even(t, r, e)?;
            op.diag(&mut work, e, t, Parity::Even, Dagger::Yes);
            op.diag(&mut work, t, e, Parity::Even, Dagger::No);
            solves.forward_even(e, t)
        };
        let done = solve();
        if let Some(back) = back {
            *x = back();
        }
        done.map(|_| 0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::preconditioner::multigrid::PvEoParams;

    #[test]
    fn a_sweep_stops_a_hundred_times_below_what_is_needed() {
        assert!((tolerance_for(1e-16) / 1e-18 - 1.0).abs() < 1e-12);
        assert_eq!(tolerance_for(1e-24), 1e-20);
        assert!((tolerance_for(0.9) / 0.9e-2 - 1.0).abs() < 1e-12);
        assert_eq!(tolerance_for(100.0), 1e-2);
    }

    /// A sweep that raised the residual is taken back and ends the sweeps; one that lowered it stays.
    #[test]
    fn a_sweep_that_does_not_lower_the_residual_is_taken_back() {
        let lat = Lattice::single_node([4, 4, 4, 4]);
        let e: crate::Field<f64, crate::Spinor> = crate::random_spinor(&lat, 1, 13);
        let mut x = e.zeros_like();
        let mut before = None;
        assert!(undo_a_useless_sweep(&mut before, &mut x, &e, &[1.0]).is_ok());
        x.copy_from(&e);
        assert!(undo_a_useless_sweep(&mut before, &mut x, &e, &[1e-6]).is_ok());
        assert_eq!(x.as_slice(), e.as_slice());
        match undo_a_useless_sweep(&mut before, &mut x, &e, &[1e-5]) {
            Err(SolveError::NotConverged(info)) => assert_eq!(info.residual_sqr, [1e-6]),
            other => panic!("{other:?}"),
        }
        assert!(x.as_slice().iter().all(|v| *v == 0.0));
    }

    /// A solve that stalls takes few iterations: it asks for the rebuild by not converging.
    #[test]
    fn a_solve_that_did_not_converge_asks_for_a_rebuild() {
        let mg = MdwfMultigridSettings::new([2, 2, 2, 2], 8, PvEoParams::default());
        let mut setup = DwfMultigridSetup::new(mg, Stop::simple(1e-10, 200));
        setup.rebuild_growth = 1.5;
        setup.after_solve(false, 20.0, true);
        setup.after_solve(true, 20.0, true);
        assert!(!setup.rebuild_due && !setup.after_stall);
        setup.after_solve(true, 31.0, true);
        assert!(setup.rebuild_due && !setup.after_stall);
        setup.after_solve(true, 11.0, false);
        assert!(setup.rebuild_due && setup.after_stall);
        // The first solve without a guess takes more than the next: growth is from the fewest.
        setup.after_solve(false, 29.0, true);
        setup.after_solve(true, 18.0, true);
        setup.after_solve(true, 26.0, true);
        assert!(!setup.rebuild_due);
        setup.after_solve(true, 28.0, true);
        assert!(setup.rebuild_due);
        // The retry stalls too, and CG finishes: the parts just made are not kept.
        setup.after_solve(false, 11.0, false);
        assert!(setup.rebuild_due && setup.after_stall && setup.baseline.is_none());
        setup.after_solve(false, 20.0, true);
        assert!(!setup.rebuild_due && !setup.after_stall && setup.baseline == Some(20.0));
    }
}
