//! Möbius domain-wall solves on the GPU (`Main.backend : cuda_bridge`): the Pauli-Villars
//! preconditioned operator on the even sites and the outer solver on the device, without or
//! with the Chebyshev preconditioner or the multigrid.
//!
//! The multigrid is on the device: the filter of its test vectors and their bootstrap, the
//! prolongation, the coarse operators, and the cycle with its coarse solves; above the
//! coarse lattice in single precision unless `MultiGrid.fine_precision` says double (the
//! outer solver is in double precision either way), and so are levels below the coarse
//! lattice.
//!
//! The five-dimensional source, the residual of the solution (by the operator on the whole
//! lattice, not the one that was solved) and its four-dimensional fields are made on the
//! device as well: the CPU has the four-dimensional source, the random right-hand sides and
//! the contractions.

use super::mdwf::{load, solve_sources, SourceFields};
use super::memory_line;
use super::params::{Params, PrecisionType, PreconditionerType, SolverType};
use crate::backend::cuda_bridge::mdwf_backend::OnDevice;
use crate::backend::cuda_bridge::multigrid::top_of;
use crate::backend::cuda_bridge::{
    CudaError, CudaMdwf, DeviceCorrection, DeviceParities, DeviceReal, DeviceSpinor,
};
use crate::fermion::{FermionOp, PvRatio};
use crate::field::park::{Park, Parked};
use crate::solver::preconditioner::multigrid::{MdwfBackend, SetupStage};
use crate::solver::SolveError;
use crate::solver::{Chebyshev, Stop};
use crate::{random_fifth, Field, Gauge, Half, Lattice, LinearFn, Parity, Spinor, Vector, C64};
use std::error::Error;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Whether `RUTTICE_CHECKSUM` asks for the checksums of the stages of a run.
fn checksums() -> bool {
    crate::env::switch("RUTTICE_CHECKSUM")
}

/// With `RUTTICE_CHECKSUM` set, a line with the checksum of what a stage of the run made, to
/// compare runs bit by bit and find where they part.
fn checksum_line(
    out: &mut dyn Write,
    what: &str,
    sum: impl FnOnce() -> Result<u64, CudaError>,
) -> Result<(), Box<dyn Error>> {
    if checksums() {
        writeln!(out, "  checksum of {what}: {:016x}", sum()?)?;
    }
    Ok(())
}

/// The memory of the host and that of the program's fields on the device, for a report.
fn memory() -> String {
    let (now, peak) = crate::backend::cuda_bridge::device_memory();
    let gb = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
    format!(
        "{}; device {:.2} GB, peak {:.2} GB",
        memory_line(),
        gb(now),
        gb(peak)
    )
}
type H = Field<f64, Spinor, Half>;

/// (D, the second factor): the operators a multigrid is built from, or is for. The second
/// factor is D_PV, or D itself for the normal equations.
type Pair<'a, Op> = (&'a Op, &'a Op);

/// The operators of a run on the device in the precision `T`, on the same links there, and
/// the shape of the fields on either parity.
struct Operators<T: DeviceReal> {
    /// With Neff's α: those of the operator that is solved.
    op: CudaMdwf<T>,
    pv: Option<CudaMdwf<T>>,
    /// Plain, for the multigrid.
    plain: Option<CudaMdwf<T>>,
    plain_pv: Option<CudaMdwf<T>>,
    even: DeviceSpinor<T>,
    odd: DeviceSpinor<T>,
}

impl<T: DeviceReal> Operators<T> {
    /// `with_plain`: with the plain operators as well.
    fn new(
        params: &Params,
        lat: &Arc<Lattice>,
        u: &Field<f64, Gauge>,
        with_plain: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let fo = &params.fopr;
        let mut op = CudaMdwf::new(lat, params.mdwf_params(fo.mass()))?;
        op.set_gauge(u)?;
        op.set_alpha(fo.neff_alpha);
        let make = |mass: f64, alpha: f64| -> Result<CudaMdwf<T>, Box<dyn Error>> {
            let mut other = CudaMdwf::on_the_links_of(&op, params.mdwf_params(mass))?;
            other.set_alpha(alpha);
            Ok(other)
        };
        let (m_pv, (_, normal)) = (fo.quark_mass_pauli_villars, params.form());
        Ok(Self {
            pv: match normal {
                true => None,
                false => Some(make(m_pv, fo.neff_alpha_pauli_villars)?),
            },
            plain: match with_plain {
                true => Some(make(fo.mass(), 1.0)?),
                false => None,
            },
            plain_pv: match with_plain && !normal {
                true => Some(make(m_pv, 1.0)?),
                false => None,
            },
            even: DeviceSpinor::shape_half(lat, fo.ls(), Parity::Even)?,
            odd: DeviceSpinor::shape_half(lat, fo.ls(), Parity::Odd)?,
            op,
        })
    }

    fn outer(&self) -> Pair<'_, CudaMdwf<T>> {
        (&self.op, self.pv.as_ref().unwrap_or(&self.op))
    }

    fn plain(&self) -> Result<Pair<'_, CudaMdwf<T>>, Box<dyn Error>> {
        let d = self
            .plain
            .as_ref()
            .ok_or("the plain operators were not made")?;
        Ok((d, self.plain_pv.as_ref().unwrap_or(d)))
    }
}

pub(super) fn run(
    params: &Params,
    file: &Path,
    lat: &Arc<Lattice>,
    u: &Field<f64, Gauge>,
    seeds: (u64, u64),
    out: &mut dyn Write,
) -> Result<(), Box<dyn Error>> {
    let fo = &params.fopr;
    let ls = fo.ls();
    let (form, _) = params.form();
    let s = &params.solver;
    let detailed = matches!(
        params.main.verbose_level,
        super::params::VerboseLevel::Detailed | super::params::VerboseLevel::Paranoiac
    );
    let start = Instant::now();

    // The multigrid, all of it on the device (`mdwf_backend::OnDevice`, as in HMC).
    let mg = match (params.multigrid(), &params.multigrid) {
        (Some(_), Some(mg)) => Some(mg),
        _ => None,
    };
    let settings = mg.map(|mg| mg.mdwf_settings(PrecisionType::Single));
    if lat.comm.size() > 1 {
        if let Some(why) = settings
            .as_ref()
            .and_then(|m| m.refused_on_several(lat.local))
        {
            return Err(format!("Main.backend cuda_bridge on several processes: {why}").into());
        }
    }
    if settings.is_some_and(|m| {
        !DeviceCorrection::<f64, f32>::supports(&m.cycle)
            || !DeviceCorrection::<f64, f32>::supports(&m.bootstrap.cycle)
    }) {
        return Err("the coarse solvers of this multigrid are not on the device".into());
    }
    let ops = Operators::<f64>::new(params, lat, u, settings.is_some())?;
    let (even, odd, outer) = (&ops.even, &ops.odd, ops.outer());
    let outers = [(outer.0, outer.1, form)];
    let backend = OnDevice;
    // The test vectors from a checkpoint, or filtered; improved by the bootstrap, P, the levels
    // and the coarse parts made of them; reported as they are made.
    let built = match (mg, &settings) {
        (Some(mg), Some(m)) => {
            let kept = match &mg.setup.checkpoint {
                Some(path) => {
                    let mut like = H::with_shape(lat, 24, ls, 1, 1);
                    like.set_parity(Parity::Even);
                    let path = file.parent().map_or(path.clone(), |dir| dir.join(path));
                    Some(backend.vectors_from_host(&load(&path, &like, m.test_vectors)?, m)?)
                }
                None => None,
            };
            let mut failed: Option<std::io::Error> = None;
            let mut ended = None;
            let mut report = |stage: SetupStage<'_>| {
                if let SetupStage::Ended { round, .. } = stage {
                    ended = Some(round);
                }
                let line = match stage {
                    SetupStage::Filtered(theta) => writeln!(
                        out,
                        "  filter on the device: Ritz values of Ã†Ã {:.3e} .. {:.3e} ({:.0} s); {}",
                        theta[0],
                        theta[theta.len() - 1],
                        start.elapsed().as_secs_f64(),
                        memory()
                    ),
                    SetupStage::Round { round, lowest } => writeln!(
                        out,
                        "  bootstrap round {}: lowest Ritz value of Ã†Ã {lowest:.3e}; {:.0} s; {}",
                        round + 1,
                        start.elapsed().as_secs_f64(),
                        memory()
                    ),
                    SetupStage::Ended {
                        round,
                        lowest,
                        probed,
                    } => writeln!(
                        out,
                        "  bootstrap round {} not needed: its cycle lowers {lowest:.3e} to {probed:.3e}; {:.0} s; {}",
                        round + 1,
                        start.elapsed().as_secs_f64(),
                        memory()
                    ),
                    SetupStage::Levels {
                        pauli_villars: false,
                        applications,
                        seconds,
                    } => writeln!(
                        out,
                        "  levels below the coarse lattice {:?} (refinement {:?}) on the device: {applications} coarse applications ({seconds:.0} s); {}",
                        mg.super_blocks(),
                        mg.level_bootstrap().iter().map(|b| (b.rounds, b.iterations)).collect::<Vec<_>>(),
                        memory()
                    ),
                    SetupStage::Levels {
                        pauli_villars: true,
                        applications,
                        seconds,
                    } => writeln!(
                        out,
                        "  the same levels for the Pauli-Villars factor on the device: {applications} coarse applications ({seconds:.0} s); {}",
                        memory()
                    ),
                    SetupStage::Kept => writeln!(
                        out,
                        "  P, the coarse operators and the levels of that cycle kept for the solve; {:.0} s; {}",
                        start.elapsed().as_secs_f64(),
                        memory()
                    ),
                    SetupStage::Checksum(what, sum) => match checksums() {
                        true => writeln!(out, "  checksum of {what}: {:016x}", sum()),
                        false => Ok(()),
                    },
                };
                if let Err(e) = line {
                    failed.get_or_insert(e);
                }
            };
            let plain = ops.plain()?;
            let (mut vectors, mut parts, _) =
                backend.rebuild(plain, &outers, lat, m, kept, true, None, &mut report)?;
            // exp/ls16-diag, RUTTICE_REPAIR (with RUTTICE_DIAG=1, two grids): up to three rounds
            // of the shifted power iteration on the cycle; while its λ_min is below 0.1, v = P c
            // and w = D v of its last coarse correction replace the last two columns not yet
            // replaced, and P with the coarse parts is made again from the same test vectors.
            if crate::env::switch("RUTTICE_REPAIR") {
                use crate::backend::cuda_bridge::correction::{REPAIR_COLUMNS, REPAIR_STASH};
                if !crate::env::switch("RUTTICE_DIAG") || m.levels.count != 0 {
                    return Err("RUTTICE_REPAIR needs RUTTICE_DIAG=1 and no levels".into());
                }
                for round in 0..=3 {
                    let lambda = {
                        let cycles = backend.cycles(plain, &outers, lat, m, &parts)?;
                        let mut cycle = cycles.cycle(0);
                        let b = DeviceSpinor::from_host(&random_fifth(lat, ls, 92))?;
                        use crate::fermion::SplitParity;
                        let mut half = DeviceParities.half_like(&b, Parity::Even);
                        DeviceParities.extract(&mut half, &b, Parity::Even);
                        let mut y = half.zeros_like();
                        crate::env::DIAG_POWER.with(|p| p.set(true));
                        cycle.mult(&mut y, &half);
                        crate::env::REPAIR_LAMBDA.with(|l| l.get())
                    };
                    eprintln!("  repair round {round}: lambda_min {lambda:.4e}");
                    // RUTTICE_REPAIR_FORCE: one round whatever λ_min (small test lattices).
                    let forced = crate::env::switch("RUTTICE_REPAIR_FORCE");
                    if (lambda > 0.1 && !(forced && round == 0))
                        || round == 3
                        || (forced && round == 1)
                    {
                        break;
                    }
                    let pair = REPAIR_STASH
                        .with(|s| s.borrow_mut().take())
                        .ok_or("RUTTICE_REPAIR: no coarse solution was kept")?;
                    REPAIR_COLUMNS.with(|c| c.borrow_mut().push(pair));
                    // The old P and coarse parts first: the device holds one set.
                    drop(parts);
                    let (v, p, _) = backend.rebuild(
                        plain,
                        &outers,
                        lat,
                        m,
                        Some(vectors),
                        false,
                        None,
                        &mut report,
                    )?;
                    vectors = v;
                    parts = p;
                }
            }
            if let Some(e) = failed {
                return Err(e.into());
            }
            Some((vectors, parts, super::rounds_done(m, ended)))
        }
        _ => None,
    };
    // `Setup.bootstrap_maximum_number_of_rounds`: where GCR stalls, one more bootstrap round
    // of the kept test vectors, P and the coarse parts made again, and the solve goes on from
    // the solution so far, up to that many rounds in all. The cycle is then made for every
    // solve from the parts of now.
    let stall_rounds = built
        .as_ref()
        .and_then(|(_, _, m)| m.bootstrap.max_rounds)
        .filter(|_| {
            s.preconditioner_type == PreconditionerType::Multigrid
                && s.solver_type == SolverType::Gcr
        });
    if stall_rounds.is_some()
        && (crate::env::switch("RUTTICE_GCR_F32") || crate::env::switch("RUTTICE_DAGGER_TEST"))
    {
        return Err("MultiGrid.Setup.bootstrap_maximum_number_of_rounds: not with the diagnostics RUTTICE_GCR_F32 and RUTTICE_DAGGER_TEST".into());
    }
    let mut built = built;
    let cycles = match (stall_rounds, &built) {
        (None, Some((_, parts, m))) => {
            Some(backend.cycles(ops.plain()?, &outers, lat, m, parts)?)
        }
        _ => None,
    };
    let mut stall_cycles = match (stall_rounds, &built) {
        (Some(_), Some((_, parts, m))) => {
            Some(backend.cycles(ops.plain()?, &outers, lat, m, parts)?)
        }
        _ => None,
    };
    // With stall rounds the cycle is made for every solve from the parts. Making it once now
    // puts M_c (made with the first cycle, then kept with the parts) into the setup.
    if let Some(c) = &stall_cycles {
        drop(c.cycle(0));
    }
    // Its work fields are made for each product: between products they would wait beside
    // those of the cycle.
    let operator = || PvRatio::new(outer.0, outer.1, form, even, odd).release_scratch();
    let mut pre: Option<Box<dyn LinearFn<DeviceSpinor> + '_>> = match s.preconditioner_type {
        PreconditionerType::Chebyshev => {
            let c = s.chebyshev_settings();
            let hi = top_of(&mut operator(), lat, even, 5, 50)?;
            Some(Box::new(Chebyshev::new(
                operator(),
                c.number_of_steps,
                hi / c.interval_ratio,
                hi,
                even,
            )))
        }
        PreconditionerType::None => None,
        PreconditionerType::Multigrid if stall_rounds.is_some() => None,
        PreconditionerType::Multigrid => Some(
            cycles
                .as_ref()
                .ok_or("the multigrid was not made")?
                .cycle(0),
        ),
    };
    writeln!(
        out,
        "  setup on the device: {:.0} s; {}",
        start.elapsed().as_secs_f64(),
        memory()
    )?;
    crate::env::DUMP_ARMED.with(|a| a.set(std::env::var_os("RUTTICE_DUMP_QUARK").is_some()));
    crate::env::MR_ARMED.with(|a| {
        a.set(
            std::env::var_os("RUTTICE_MR").is_some() || std::env::var_os("RUTTICE_MR_K").is_some(),
        )
    });
    writeln!(
        out,
        "  basis lifts: {:?}",
        crate::solver::preconditioner::multigrid::Lifts::from_env()
    )?;

    let op = &ops.op;
    // RUTTICE_CGNE_SCHUR: CG on Ŝ†Ŝ, Ŝ = M_ee K the Schur complement, in place of K†K (the
    // comparison of the two normal equations, Fig. cgform of the note). RUTTICE_CGNE_NORMAL_STOP:
    // CG stops on |r|²/|b|² of its normal equations, without the check of |D x − b|² and without
    // corrections, the rule of that comparison.
    let schur_normal = crate::env::switch("RUTTICE_CGNE_SCHUR");
    let normal_stop = crate::env::switch("RUTTICE_CGNE_NORMAL_STOP");
    if (schur_normal || normal_stop)
        && (s.solver_type != SolverType::Cg
            || pre.is_some()
            || s.mixed().is_some()
            || form != crate::fermion::EoForm::Left
            || ops.pv.is_some())
    {
        return Err("RUTTICE_CGNE_SCHUR and RUTTICE_CGNE_NORMAL_STOP are for CG on Normal_left in double precision without a preconditioner".into());
    }
    let mut a = operator();
    if schur_normal {
        a = a.on_schur_complement();
        writeln!(out, "  CG on Ŝ†Ŝ (RUTTICE_CGNE_SCHUR), not K†K")?;
    }
    if normal_stop {
        writeln!(
            out,
            "  CG stops on its normal equations, no corrections (RUTTICE_CGNE_NORMAL_STOP)"
        )?;
    } else {
        // The solvers stop on |D x − b|²/|b|² (one more field on the even sites).
        a.keep_true_residual();
    }
    // Mixed precision (CGNE only): CG in single precision on K†K, K the left Schur factor of the
    // operator in single precision on the links of `op`, with reliable updates in double
    // precision each time |r|² has fallen by `drop_sqr`.
    let mut single = match s.mixed() {
        Some(drop_sqr) => {
            let mut op32 = CudaMdwf::<f32>::converted_from(op, params.mdwf_params(fo.mass()))?;
            op32.set_alpha(op.alpha());
            Some((
                crate::fermion::SingleEven::new(op32, lat, drop_sqr),
                drop_sqr,
            ))
        }
        None => None,
    };
    // RUTTICE_DAGGER_TEST: instead of the sources, the solves with D† of the note (Sec. IV) on
    // this lattice, with the multigrid of D: a random b (seed 91) and the residual
    // r = b − D†D x0 of one sweep of the normal equations (D† w0 = b and D x0 = w0 to 1e-10 on
    // their even-site systems), each solved with D by GCR(k) on Ã with the cycle M, and with D†
    // by GCR(k) on K† with Γ5 M Γ5 (`adjoint_by_gamma5`, as in HMC), one cycle per step. These
    // solves stop as the solves of the sources: |X x − b|²/|b|² of the parameter file on the
    // whole lattice, X = D or D†, with corrections X δ = b − X x after the first solve.
    if crate::env::switch("RUTTICE_DAGGER_TEST") {
        if form != crate::fermion::EoForm::Right || ops.op.alpha() != 1.0 {
            return Err(
                "RUTTICE_DAGGER_TEST needs operator_type PV_right and neff_alpha 1.0".into(),
            );
        }
        let m = pre
            .as_mut()
            .ok_or("RUTTICE_DAGGER_TEST needs preconditioner_type MG")?
            .as_mut();
        let (d, pv) = outer;
        let k = s.number_of_kept_directions;
        let outcome = |info: Result<crate::solver::SolveInfo, crate::solver::SolveError>| match info
        {
            Ok(i) => (i.iterations, true),
            Err(crate::solver::SolveError::NotConverged(i)) => (i.iterations, false),
            Err(_) => (0, false),
        };
        let solve_d = |m: &mut dyn LinearFn<DeviceSpinor>,
                       x: &mut DeviceSpinor,
                       b: &DeviceSpinor,
                       max: usize,
                       tol: f64| {
            let mut a = PvRatio::new(d, pv, crate::fermion::EoForm::Right, even, odd);
            let mut rhs = even.zeros_with(b.num_vectors());
            a.right_hand_side(&DeviceParities, &mut rhs, b);
            let mut y = rhs.zeros_like();
            // The true residual is recomputed and GCR restarted every 100 steps, as in the
            // solves of the sources (`maximum_number_of_iteration` of the files).
            let stop = Stop {
                tolerance_sqr: tol,
                max_iterations: max.min(100),
                max_restarts: max.div_ceil(100).saturating_sub(1),
            };
            let info = crate::solver::Solver::solve(
                &mut crate::solver::Gcr::new(stop, k),
                &mut a,
                Some(m),
                &mut y,
                &rhs,
            );
            a.solution(&DeviceParities, x, &y, b);
            outcome(info)
        };
        let gamma5 = |o: &mut DeviceSpinor, i: &DeviceSpinor| d.mult_gamma5_on(o, i);
        // D† w = b in the three parts of `adjoint_by_gamma5`, b on the host while the even
        // sites are solved (as the solves with D keep their fields of the whole lattice there).
        let solve_dag = |m: &mut dyn LinearFn<DeviceSpinor>,
                         w: &mut DeviceSpinor,
                         b: DeviceSpinor,
                         max: usize,
                         tol: f64,
                         k: usize|
         -> Result<(DeviceSpinor, (usize, bool)), Box<dyn Error>> {
            let rhs = crate::fermion::adjoint_by_gamma5_rhs(d, &DeviceParities, &b);
            let parked = b.stash()?;
            let mut gcr = crate::solver::Gcr::new(Stop::simple(tol, max), k);
            let (mut x_e, mut z) = (rhs.zeros_like(), rhs.zeros_like());
            let info = crate::fermion::adjoint_by_gamma5_even(
                (d, pv),
                &gamma5,
                m,
                &mut gcr,
                (even, odd),
                &rhs,
                (&mut x_e, &mut z),
            );
            drop((z, rhs));
            let b = parked.restore()?;
            crate::fermion::adjoint_by_gamma5_finish(d, &DeviceParities, &x_e, &b, w);
            Ok((b, outcome(info)))
        };
        // B5 = b − cY: the site-local part C = d+ + d- Y of the operator with d+ = b, d- = −c
        // (M5 = 3, b − 1, c + 1), so that Γ5 D† Γ5 = 1 + Y + B5 W = B5 D B5⁻¹ and
        // D† w = b is D y = B5⁻¹ Γ5 b, w = Γ5 B5 y.
        let b5 = {
            let p = *d.params();
            crate::backend::cuda_bridge::CudaMdwf::on_the_links_of(
                d,
                crate::fermion::MdwfParams {
                    m5: 3.0,
                    b: p.b - 1.0,
                    c: p.c + 1.0,
                    ..p
                },
            )?
        };
        let b5_apply = |x: &DeviceSpinor, inverse: bool| {
            use crate::fermion::{Dagger, EvenOdd, SplitParity};
            let mut out = x.zeros_like();
            let mut work = b5.even_odd_work();
            for parity in [Parity::Even, Parity::Odd] {
                let mut h = DeviceParities.half_like(x, parity);
                DeviceParities.extract(&mut h, x, parity);
                let mut g = h.zeros_like();
                match inverse {
                    false => b5.diag(&mut work, &mut g, &h, parity, Dagger::No),
                    true => b5.diag_inv(&mut work, &mut g, &h, parity, Dagger::No),
                }
                DeviceParities.insert(&mut out, &g);
            }
            out
        };
        let g5_of = |x: &DeviceSpinor| {
            let mut out = x.zeros_like();
            d.mult_gamma5_on(&mut out, x);
            out
        };
        // X x = b to |X x − b|²/|b|² < `tolerance` on the whole lattice, from b on the host: the
        // first solve by `step` to `tolerance` on its own system, then at most MAX_CORRECTIONS
        // corrections X δ = b − X x to `correction_tolerance`, all within `max` iterations. The
        // solution waits on the host during a solve. Returns the iterations of all the solves,
        // whether the tolerance was reached and |X x − b|²/|b|².
        let tolerance = s.stop().tolerance_sqr;
        type Step<'a> = dyn FnMut(DeviceSpinor, f64, usize) -> Result<(DeviceSpinor, (usize, bool)), Box<dyn Error>>
            + 'a;
        let corrected = |variant: crate::fermion::Variant,
                         b_host: &crate::backend::cuda_bridge::Stashed<f64>,
                         max: usize,
                         step: &mut Step<'_>|
         -> Result<(usize, bool, f64), Box<dyn Error>> {
            let mut bb = [0.0];
            b_host.restore()?.norm_sqr(&mut bb);
            let (mut its, mut tol, mut corrections) = (0, tolerance, 0);
            let mut target = b_host.restore()?;
            let mut x_host: Option<crate::backend::cuda_bridge::Stashed<f64>> = None;
            loop {
                let (delta, (it, ok)) = step(target, tol, max - its)?;
                its += it;
                let x = match x_host.take() {
                    None => delta,
                    Some(h) => {
                        let mut x = h.restore()?;
                        x.axpy(&[C64::new(1.0, 0.0)], &delta);
                        x
                    }
                };
                let b = b_host.restore()?;
                let mut r = b.zeros_like();
                d.mult(&mut d.work(), &mut r, &x, variant);
                r.aypx(&[C64::new(-1.0, 0.0)], &b);
                drop(b);
                let mut rr = [0.0];
                r.norm_sqr(&mut rr);
                let rel = rr[0] / bb[0];
                if rel <= tolerance || !ok || its >= max || corrections >= super::MAX_CORRECTIONS {
                    return Ok((its, rel <= tolerance, rel));
                }
                x_host = Some(x.stash()?);
                tol = super::correction_tolerance(tolerance, &rr, &bb);
                target = r;
                corrections += 1;
            }
        };
        let b = DeviceSpinor::from_host(&random_fifth(lat, ls, 91))?;
        let b_host = b.stash()?;
        // The sweep.
        let b = b_host.restore()?;
        let mut w0 = b.zeros_like();
        let (b, (it_w, ok_w)) = solve_dag(m, &mut w0, b, 2000, 1e-10, k)?;
        drop(b);
        let mut x0 = w0.zeros_like();
        let (it_x, ok_x) = solve_d(m, &mut x0, &w0, 2000, 1e-10);
        drop(w0);
        let mut dx = x0.zeros_like();
        d.mult(&mut d.work(), &mut dx, &x0, crate::fermion::Variant::D);
        drop(x0);
        let b = b_host.restore()?;
        let mut r = b.zeros_like();
        d.mult(&mut d.work(), &mut r, &dx, crate::fermion::Variant::Dagger);
        drop(dx);
        r.aypx(&[C64::new(-1.0, 0.0)], &b);
        let (mut nr, mut nb) = ([0.0], [0.0]);
        r.norm_sqr(&mut nr);
        b.norm_sqr(&mut nb);
        drop(b);
        let r_host = r.stash()?;
        writeln!(
            out,
            "  sweep: D† w0 = b by GCR({k}) with Γ5 M Γ5 {it_w} its (converged {ok_w}), D x0 = w0 {it_x} its (converged {ok_x}); |b − D†D x0|²/|b|² = {:.1e}",
            nr[0] / nb[0]
        )?;
        for (name, host) in [("random b", &b_host), ("sweep residual r", &r_host)] {
            let before = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            let t = Instant::now();
            let (it, ok, rel) = corrected(
                crate::fermion::Variant::D,
                host,
                300,
                &mut |target, tol, max| {
                    let mut x = target.zeros_like();
                    let r = solve_d(&mut *m, &mut x, &target, max, tol);
                    Ok((x, r))
                },
            )?;
            let after = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            writeln!(
                out,
                "  {name}: D  by GCR({k}) with M:      {it:4} its{}  |Dx − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications",
                if ok { "" } else { " (not converged)" },
                t.elapsed().as_secs_f64(),
                after - before
            )?;
            let t = Instant::now();
            let (it, ok, rel) = corrected(
                crate::fermion::Variant::Dagger,
                host,
                300,
                &mut |target, tol, max| {
                    let mut w = target.zeros_like();
                    let (_, r) = solve_dag(&mut *m, &mut w, target, max, tol, k)?;
                    Ok((w, r))
                },
            )?;
            let later = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            writeln!(
                out,
                "  {name}: D† by GCR({k}) with Γ5 M Γ5: {it:4} its{}  |D†w − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications; {}",
                if ok { "" } else { " (not converged)" },
                t.elapsed().as_secs_f64(),
                later - after,
                memory()
            )?;
            // The same with eight kept directions (Sec. V.B.2 of the note: a larger Krylov space
            // against the stall of GCR(2)).
            let t = Instant::now();
            let (it, ok, rel) = corrected(
                crate::fermion::Variant::Dagger,
                host,
                300,
                &mut |target, tol, max| {
                    let mut w = target.zeros_like();
                    let (_, r) = solve_dag(&mut *m, &mut w, target, max, tol, 8)?;
                    Ok((w, r))
                },
            )?;
            let eighth = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            writeln!(
                out,
                "  {name}: D† by GCR(8) with Γ5 M Γ5: {it:4} its{}  |D†w − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications",
                if ok { "" } else { " (not converged)" },
                t.elapsed().as_secs_f64(),
                eighth - later
            )?;
            let later = eighth;
            // The same D† w = b by one solve with D.
            let t = Instant::now();
            let (it, ok, rel) = corrected(
                crate::fermion::Variant::Dagger,
                host,
                300,
                &mut |target, tol, max| {
                    let src = b5_apply(&g5_of(&target), true);
                    drop(target);
                    let mut y = src.zeros_like();
                    let r = solve_d(&mut *m, &mut y, &src, max, tol);
                    drop(src);
                    Ok((g5_of(&b5_apply(&y, false)), r))
                },
            )?;
            let last = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            writeln!(
                out,
                "  {name}: D† by D, Γ5 B5 D⁻¹ B5⁻¹ Γ5:  {it:4} its{}  |D†w − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications",
                if ok { "" } else { " (not converged)" },
                t.elapsed().as_secs_f64(),
                last - later
            )?;
        }
        return Ok(());
    }

    // Solves D ψ = b (any number of vectors) and reports it in one line, under `label`.
    let solve = |b: DeviceSpinor,
                 label: &str,
                 out: &mut dyn Write|
     -> Result<DeviceSpinor, Box<dyn Error>> {
        let nv = b.num_vectors();
        // The tolerance of the parameter file is on |D x − b|²/|b|²: after the first solve,
        // corrections D δ = b − D x until it is reached. b, the solution so far and the
        // right-hand side of a correction wait on the host during the solves.
        let tolerance = s.stop().tolerance_sqr;
        let mut bb = vec![0.0; nv];
        b.norm_sqr(&mut bb);
        let b_host = b.park()?;
        let (mut x_host, mut target_host): (
            Option<Parked<DeviceSpinor>>,
            Option<Parked<DeviceSpinor>>,
        ) = (None, None);
        let mut rr = vec![0.0; nv];
        let coarse_before = cycles.as_ref().map(|c| c.coarse_applications());
        // With `stall_rounds`: the coarse applications of the cycles made per solve, the rounds
        // added and their seconds.
        let (mut coarse_own, mut added, mut adding) = (0, 0, 0.0);
        let counted = crate::meter::Counts::now();
        let start = Instant::now();
        // The seconds of the solves themselves, as without corrections: not the right-hand
        // sides, the solutions, the residuals of D or the copies to the host between them.
        let mut solving = std::time::Duration::ZERO;
        let (mut results, mut history) = (Vec::new(), None);
        let mut worst;
        let x = loop {
            let target = match &target_host {
                None => DeviceSpinor::restore(&b_host)?,
                Some(t) => DeviceSpinor::restore(t)?,
            };
            let stop = match results.len() {
                0 => s.stop(),
                _ => Stop {
                    tolerance_sqr: super::correction_tolerance(tolerance, &rr, &bb),
                    ..s.stop()
                },
            };
            crate::solver::preconditioner::multigrid::memdiag("solve start");
            let mut rhs = even.zeros_with(nv);
            a.right_hand_side(&DeviceParities, &mut rhs, &target);
            let target = target.park()?;
            let mut sol = rhs.zeros_like();
            crate::solver::preconditioner::multigrid::memdiag("solve rhs and solution");
            let began = Instant::now();
            let mut stalled = false;
            let (result, recorded) = if stall_rounds.is_some() {
                let cycles = stall_cycles.as_ref().expect("checked above");
                let before = cycles.coarse_applications();
                let mut cycle = cycles.cycle(0);
                let mut g = crate::solver::Gcr::new(stop, s.number_of_kept_directions)
                    .stalling(super::STALL_WINDOW, super::STALL_FACTOR);
                if detailed {
                    g = g.recording();
                }
                let solved = crate::solver::Solver::solve(
                    &mut g,
                    &mut a,
                    Some(cycle.as_mut()),
                    &mut sol,
                    &rhs,
                );
                stalled = g.stalled;
                drop(cycle);
                coarse_own += cycles.coarse_applications() - before;
                (solved, g.history.take())
            } else {
                let m = pre
                    .as_mut()
                    .map(|m| m.as_mut() as &mut dyn LinearFn<DeviceSpinor>);
                match (s.solver_type, single.as_mut()) {
                    (SolverType::Cg, Some((sc, drop_sqr))) => {
                        let solved = sc.reliable_normal(&mut a, &mut sol, &rhs, stop, *drop_sqr);
                        (solved, None)
                    }
                    // exp/ls16-diag: GCR with its kept pairs in single precision.
                    (SolverType::Gcr, _) if crate::env::switch("RUTTICE_GCR_F32") => {
                        let like = rhs.shape_in::<f32>()?;
                        let mut g =
                            crate::solver::GcrLow::new(stop, s.number_of_kept_directions, like);
                        if detailed {
                            g = g.recording();
                        }
                        let solved = g.solve(&mut a, m, &mut sol, &rhs);
                        (solved, g.history.take())
                    }
                    _ => s.solve_with(stop, &mut a, m, &mut sol, &rhs, detailed),
                }
            };
            solving += began.elapsed();
            crate::solver::preconditioner::multigrid::memdiag("solve end");
            match (&mut history, recorded) {
                (None, r) => history = r,
                // After an added round: the steps of the solve that goes on, after those before.
                (Some(h), Some(r)) if added > 0 => h.extend(r),
                _ => {}
            }
            if results.is_empty() {
                checksum_line(out, &format!("the solution of {label}"), || sol.checksum())?;
            }
            // δ^(α), then δ = Q δ^(α), the correction for the plain operator.
            let target = DeviceSpinor::unpark(target)?;
            let mut delta = target.zeros_like();
            a.solution(&DeviceParities, &mut delta, &sol, &target);
            drop((rhs, sol, target));
            if op.alpha() != 1.0 {
                let mut plain = delta.zeros_like();
                op.mult_q(&mut plain, &delta, false);
                delta = plain;
            }
            let x = match x_host.take() {
                None => delta,
                Some(h) => {
                    let mut x = DeviceSpinor::unpark(h)?;
                    x.axpy(&vec![C64::new(1.0, 0.0); nv], &delta);
                    drop(delta);
                    x
                }
            };
            // Its residual by the plain operator on the whole lattice, with three fields there.
            let b = DeviceSpinor::restore(&b_host)?;
            let mut r = b.zeros_like();
            op.mult_plain(&mut r, &x);
            r.aypx(&vec![C64::new(-1.0, 0.0); nv], &b);
            drop(b);
            r.norm_sqr(&mut rr);
            worst = rr.iter().zip(&bb).fold(0.0_f64, |m, (r, b)| m.max(r / b));
            let failed = result.is_err();
            let steps = match &result {
                Ok(i) | Err(SolveError::NotConverged(i)) => i.iterations,
                _ => 0,
            };
            results.push(result);
            let done = built.as_ref().map_or(0, |(_, _, m)| m.bootstrap.rounds);
            let more = stalled && worst > tolerance && stall_rounds.is_some_and(|n| done < n);
            if !more
                && (failed
                    || worst <= tolerance
                    || normal_stop
                    || results.len() - added > super::MAX_CORRECTIONS)
            {
                break x;
            }
            x_host = Some(x.park()?);
            target_host = Some(r.park()?);
            if more {
                // One more round of the kept vectors, as the run with `done + 1` rounds would do
                // it: its cycle is made of the parts of now (the P of the same vectors), then P
                // and the coarse parts of the new vectors (the cycles dropped first: the device
                // holds one set).
                let t = Instant::now();
                stall_cycles = None;
                let (vectors, parts, m) = built.take().expect("checked above");
                let mut next = m;
                next.bootstrap.first_round = done;
                next.bootstrap.rounds = done + 1;
                let mut lowest = None;
                let mut report = |stage: SetupStage<'_>| {
                    if let SetupStage::Round { lowest: l, .. } = stage {
                        lowest = Some(l);
                    }
                };
                let (vectors, parts, _) = backend.rebuild(
                    ops.plain()?,
                    &outers,
                    lat,
                    &next,
                    Some(vectors),
                    true,
                    Some(parts),
                    &mut report,
                )?;
                stall_cycles = Some(backend.cycles(ops.plain()?, &outers, lat, &next, &parts)?);
                // M_c of the new parts, into the time of the round (as at the setup).
                if let Some(c) = &stall_cycles {
                    drop(c.cycle(0));
                }
                built = Some((vectors, parts, next));
                added += 1;
                adding += t.elapsed().as_secs_f64();
                writeln!(
                    out,
                    "  {label}: GCR stalled after {steps} iterations at |Dx−b|²/|b|² {worst:.1e}: bootstrap round {}, lowest Ritz value of Ã†Ã {:.3e}; {:.0} s; {}",
                    done + 1,
                    lowest.unwrap_or(f64::NAN),
                    t.elapsed().as_secs_f64(),
                    memory()
                )?;
            }
        };
        let (seconds, all) = (solving.as_secs_f64(), start.elapsed().as_secs_f64());
        let work = crate::meter::Counts::now().since(&counted);
        let coarse = match (&cycles, coarse_before) {
            (Some(c), Some(before)) => {
                format!("; {} coarse applications", c.coarse_applications() - before)
            }
            _ if stall_rounds.is_some() => format!(
                "; {coarse_own} coarse applications; bootstrap rounds added {added} ({adding:.0} s)"
            ),
            _ => String::new(),
        };
        writeln!(
            out,
            "  {label}: {}{} {} iterations on the device{coarse}; worst |Dx−b|² {worst:.0e}; {seconds:.1} s, {}; {}; corrections {}",
            s.solver_type,
            if single.is_some() { " (mixed precision)" } else { "" },
            super::rounds_text(&results),
            work.line(all),
            memory(),
            results.len() - 1
        )?;
        super::history_lines(out, label, history);
        if results.last().is_some_and(|r| r.is_ok()) {
            super::check_solution(label, worst, tolerance)?;
        }
        Ok(x)
    };

    let mut fields = DeviceFields {
        lat,
        op,
        work: op.work(),
        ls,
    };
    solve_sources(params, lat, seeds, &mut fields, solve, out)
}

/// The fields of a run on the device, made with the operator `op` (its plain part).
struct DeviceFields<'a> {
    lat: &'a Arc<Lattice>,
    op: &'a CudaMdwf<f64>,
    work: <CudaMdwf<f64> as FermionOp<DeviceSpinor>>::Work,
    ls: usize,
}

impl SourceFields for DeviceFields<'_> {
    type Fifth = DeviceSpinor;

    fn random(&mut self, seed: u64) -> Result<DeviceSpinor, Box<dyn Error>> {
        Ok(DeviceSpinor::from_host(&random_fifth(
            self.lat, self.ls, seed,
        ))?)
    }

    fn source(&mut self, eta: &Field<f64, Spinor>) -> Result<DeviceSpinor, Box<dyn Error>> {
        let eta = DeviceSpinor::from_host(eta)?;
        let mut b = DeviceSpinor::zeros_fifth(self.lat, self.ls)?.zeros_with(eta.num_vectors());
        self.op.source_5d(&mut self.work, &mut b, &eta);
        Ok(b)
    }

    fn project(
        &mut self,
        psi: &DeviceSpinor,
        eta: &Field<f64, Spinor>,
    ) -> Result<(Field<f64, Spinor>, Field<f64, Spinor>), Box<dyn Error>> {
        let like = DeviceSpinor::from_host(eta)?;
        let (mut q, mut m) = (like.zeros_like(), like.zeros_like());
        self.op.propagator_4d(&mut q, psi);
        self.op.midpoint_4d(&mut m, psi);
        Ok((q.to_host()?, m.to_host()?))
    }
}
