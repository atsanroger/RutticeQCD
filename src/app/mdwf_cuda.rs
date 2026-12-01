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
            let mut report = |stage: SetupStage<'_>| {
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
                backend.rebuild(plain, &outers, lat, m, kept, true, &mut report)?;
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
                        &mut report,
                    )?;
                    vectors = v;
                    parts = p;
                }
            }
            if let Some(e) = failed {
                return Err(e.into());
            }
            Some((parts, *m))
        }
        _ => None,
    };
    let cycles = match &built {
        Some((parts, m)) => Some(backend.cycles(ops.plain()?, &outers, lat, m, parts)?),
        None => None,
    };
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
    let mut a = operator();
    // The solvers stop on |D x − b|²/|b|² (one more field on the even sites).
    a.keep_true_residual();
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
    // r = b − D†D x0 of one sweep of the normal equations (D† w0 = b and D x0 = w0 to 1e-10),
    // each solved with D by GCR(k) on Ã with the cycle M, and with D† by GCR(k) on K† with
    // Γ5 M Γ5 (`adjoint_by_gamma5`, as in HMC), one cycle per step, to 1e-10.
    let hsym_si = crate::env::parsed::<usize>("RUTTICE_HSYM_SI", "a number of eigenpairs");
    if crate::env::switch("RUTTICE_DAGGER_TEST") || hsym_si.is_some() {
        if form != crate::fermion::EoForm::Right || ops.op.alpha() != 1.0 {
            return Err(
                "RUTTICE_DAGGER_TEST and RUTTICE_HSYM_SI need operator_type PV_right and neff_alpha 1.0"
                    .into(),
            );
        }
        let m = pre
            .as_mut()
            .ok_or("RUTTICE_DAGGER_TEST and RUTTICE_HSYM_SI need preconditioner_type MG")?
            .as_mut();
        let (d, pv) = outer;
        let k = s.number_of_kept_directions;
        let outcome = |info: Result<crate::solver::SolveInfo, crate::solver::SolveError>| match info
        {
            Ok(i) => (i.iterations, true),
            Err(crate::solver::SolveError::NotConverged(i)) => (i.iterations, false),
            Err(_) => (0, false),
        };
        // |r|²/|b|² at the end of the last solve with D, for the progress lines of RUTTICE_HSYM_SI.
        let last_residual = std::cell::Cell::new(0.0f64);
        let solve_d = |m: &mut dyn LinearFn<DeviceSpinor>,
                       x: &mut DeviceSpinor,
                       b: &DeviceSpinor,
                       max: usize,
                       tolerance_sqr: f64| {
            let mut a = PvRatio::new(d, pv, crate::fermion::EoForm::Right, even, odd);
            let mut rhs = even.zeros_with(b.num_vectors());
            a.right_hand_side(&DeviceParities, &mut rhs, b);
            let mut y = rhs.zeros_like();
            // The true residual is recomputed and GCR restarted every 100 steps, as in the
            // solves of the sources (`maximum_number_of_iteration` of the files).
            let stop = Stop {
                tolerance_sqr,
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
            let res = match &info {
                Ok(i) | Err(crate::solver::SolveError::NotConverged(i)) => {
                    i.residual_sqr.iter().copied().fold(0.0, f64::max)
                }
                Err(_) => f64::NAN,
            };
            last_residual.set(res);
            outcome(info)
        };
        let gamma5 = |o: &mut DeviceSpinor, i: &DeviceSpinor| d.mult_gamma5_on(o, i);
        // D† w = b in the three parts of `adjoint_by_gamma5`, b on the host while the even
        // sites are solved (as the solves with D keep their fields of the whole lattice there).
        let solve_dag = |m: &mut dyn LinearFn<DeviceSpinor>,
                         w: &mut DeviceSpinor,
                         b: DeviceSpinor,
                         max: usize|
         -> Result<(DeviceSpinor, (usize, bool)), Box<dyn Error>> {
            let rhs = crate::fermion::adjoint_by_gamma5_rhs(d, &DeviceParities, &b);
            let parked = b.stash()?;
            let mut gcr = crate::solver::Gcr::new(Stop::simple(1e-10, max), k);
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
        // |X x − b|²/|b|² with X = D or D†.
        let relative = |variant: crate::fermion::Variant, x: &DeviceSpinor, b: &DeviceSpinor| {
            let mut ax = b.zeros_like();
            d.mult(&mut d.work(), &mut ax, x, variant);
            ax.axpy(&[C64::new(-1.0, 0.0)], b);
            let (mut n, mut nb) = ([0.0], [0.0]);
            ax.norm_sqr(&mut n);
            b.norm_sqr(&mut nb);
            n[0] / nb[0]
        };
        // RUTTICE_HSYM_SI=n (exp/hsym): instead of the sweep, the n eigenpairs of smallest |λ| of
        // H = Γ5 D B5⁻¹ (`fermion_mult_mode Hsym` of the eigensolver) by Lanczos on
        // H⁻¹ = B5 D⁻¹ Γ5, each D⁻¹ a solve with the multigrid to |D x − b|² < 1e-20 |b|²;
        // λ = 1/μ, every pair checked on H itself, and how Γ5 pairs them.
        if let Some(n) = hsym_si {
            use crate::eigen::{lanczos, LanczosParams, Order, ShiftInvert, Tolerance};
            let (mut solves, mut iterations, mut failed) = (0usize, 0usize, 0usize);
            let started = Instant::now();
            // |r|²/|b|² of each solve. 1e-16 (|r|/|b| = 1e-8) is below the Lanczos tolerance 1e-7;
            // 1e-20 is not reached in double when b leans on a mode with |x|/|b| ~ 1/λ_min.
            let si_tolerance =
                crate::env::parsed::<f64>("RUTTICE_HSYM_SI_TOL", "a tolerance").unwrap_or(1e-16);
            let r = {
                let mut inv = ShiftInvert(|o: &mut DeviceSpinor, i: &DeviceSpinor| {
                    let g = g5_of(i);
                    let mut y = g.zeros_like();
                    let (it, ok) = solve_d(&mut *m, &mut y, &g, 2000, si_tolerance);
                    solves += 1;
                    iterations += it;
                    failed += usize::from(!ok);
                    // Progress: Lanczos prints nothing until it ends, and a run may hit its time limit.
                    if solves <= 10 || solves % 40 == 0 {
                        eprintln!(
                            "  si: {solves} solves (this one {it}{}, |r|²/|b|² {:.1e}), {:.1} GCR iterations each, {failed} not converged; {:.0} s",
                            if ok { "" } else { "!" },
                            last_residual.get(),
                            iterations as f64 / solves as f64,
                            started.elapsed().as_secs_f64()
                        );
                    }
                    o.copy_from(&b5_apply(&y, false));
                });
                let x0 = DeviceSpinor::from_host(&random_fifth(lat, ls, 93))?;
                lanczos(
                    &mut inv,
                    &x0,
                    LanczosParams {
                        wanted: n,
                        keep: n + 16,
                        max_dim: n + 40,
                        // |H⁻¹ x − μ x| ≤ 1e-7 |μ| gives |H x − λ x| ≤ |λ| |H| |H⁻¹ x − μ x|
                        // ≤ 1e-7 |H| ≈ 1e-6.
                        tolerance: Tolerance::Relative(1e-7),
                        max_restarts: 100,
                        chebyshev: None,
                        order: Order::AbsDescending,
                        threshold: None,
                    },
                )
            };
            writeln!(
                out,
                "# Hsym by shift-invert: {n} wanted, {} kept of {}; {}; {} restarts, {} applications of H^-1, {solves} solves ({:.1} GCR iterations each, {failed} not converged); {:.0} s",
                n + 16,
                n + 40,
                if r.converged { "converged" } else { "NOT converged" },
                r.restarts,
                r.applications,
                iterations as f64 / solves.max(1) as f64,
                started.elapsed().as_secs_f64()
            )?;
            let h_of = |x: &DeviceSpinor| {
                let y = b5_apply(x, true);
                let mut hx = x.zeros_like();
                d.mult(&mut d.work(), &mut hx, &y, crate::fermion::Variant::Gamma5D);
                hx
            };
            let mut order: Vec<usize> = (0..r.values.len()).collect();
            order.sort_by(|&i, &j| r.values[j].abs().total_cmp(&r.values[i].abs()));
            writeln!(
                out,
                "#    k  lambda                  |H x - lambda x|  |H^-1 x - mu x|/|mu|"
            )?;
            for (k, &i) in order.iter().enumerate() {
                let lambda = 1.0 / r.values[i];
                let mut hx = h_of(&r.vectors[i]);
                hx.axpy(&[C64::new(-lambda, 0.0)], &r.vectors[i]);
                let mut nr = [0.0];
                hx.norm_sqr(&mut nr);
                writeln!(
                    out,
                    "  {k:4}  {lambda:+.16e}  {:.3e}         {:.3e}",
                    nr[0].sqrt(),
                    r.residuals[i] / r.values[i].abs()
                )?;
            }
            writeln!(
                out,
                "# Hsym pairing: |G_ij|^2 = |<phi_j|G5 phi_i>|^2, its sum over the found modes, |H G5 phi_i|, |phi_i|^2 on s < Ls/2 and s >= Ls/2"
            )?;
            for (k, &i) in order.iter().enumerate() {
                let g = g5_of(&r.vectors[i]);
                let overlaps: Vec<f64> = order
                    .iter()
                    .map(|&j| {
                        let mut z = [C64::ZERO];
                        r.vectors[j].dot(&g, &mut z);
                        z[0].norm_sqr()
                    })
                    .collect();
                let (best_k, best) =
                    overlaps
                        .iter()
                        .enumerate()
                        .fold(
                            (0, -1.0),
                            |(bk, b), (k, o)| if *o > b { (k, *o) } else { (bk, b) },
                        );
                let hg = h_of(&g);
                let mut nh = [0.0];
                hg.norm_sqr(&mut nh);
                let profile = super::eigen::by_s(&r.vectors[i].to_host()?);
                let low: f64 = profile[..ls / 2].iter().sum();
                writeln!(
                    out,
                    "  {k:4}  {:+.6e}  partner {best_k:3} {:+.6e}  {best:.4}  {:.4}  {:.4e}  {low:.4} {:.4}",
                    1.0 / r.values[i],
                    1.0 / r.values[order[best_k]],
                    overlaps.iter().sum::<f64>(),
                    nh[0].sqrt(),
                    1.0 - low
                )?;
            }
            return Ok(());
        }
        let b = DeviceSpinor::from_host(&random_fifth(lat, ls, 91))?;
        let b_host = b.stash()?;
        // The sweep.
        let b = b_host.restore()?;
        let mut w0 = b.zeros_like();
        let (b, (it_w, ok_w)) = solve_dag(m, &mut w0, b, 2000)?;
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
            let rhs = host.restore()?;
            let before = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            let t = Instant::now();
            let mut x = rhs.zeros_like();
            let (it, ok) = solve_d(m, &mut x, &rhs, 300, 1e-10);
            let rel = relative(crate::fermion::Variant::D, &x, &rhs);
            drop(x);
            let after = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            writeln!(
                out,
                "  {name}: D  by GCR({k}) with M:      {it:4} its{}  |Dx − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications",
                if ok { "" } else { " (not converged)" },
                t.elapsed().as_secs_f64(),
                after - before
            )?;
            let t = Instant::now();
            let mut w = rhs.zeros_like();
            let (rhs, (it, ok)) = solve_dag(m, &mut w, rhs, 300)?;
            let rel = relative(crate::fermion::Variant::Dagger, &w, &rhs);
            drop(w);
            let later = cycles.as_ref().map_or(0, |c| c.coarse_applications());
            writeln!(
                out,
                "  {name}: D† by GCR({k}) with Γ5 M Γ5: {it:4} its{}  |D†w − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications; {}",
                if ok { "" } else { " (not converged)" },
                t.elapsed().as_secs_f64(),
                later - after,
                memory()
            )?;
            // The same D† w = b by one solve with D.
            let t = Instant::now();
            let src = b5_apply(&g5_of(&rhs), true);
            let mut y = src.zeros_like();
            let (it, ok) = solve_d(m, &mut y, &src, 300, 1e-10);
            drop(src);
            let w = g5_of(&b5_apply(&y, false));
            drop(y);
            let rel = relative(crate::fermion::Variant::Dagger, &w, &rhs);
            drop(w);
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
            let m = pre
                .as_mut()
                .map(|m| m.as_mut() as &mut dyn LinearFn<DeviceSpinor>);
            let began = Instant::now();
            let (result, recorded) = match (s.solver_type, single.as_mut()) {
                (SolverType::Cg, Some((sc, drop_sqr))) => {
                    let solved = sc.reliable_normal(&mut a, &mut sol, &rhs, stop, *drop_sqr);
                    (solved, None)
                }
                // exp/ls16-diag: GCR with its kept pairs in single precision.
                (SolverType::Gcr, _) if crate::env::switch("RUTTICE_GCR_F32") => {
                    let like = rhs.shape_in::<f32>()?;
                    let mut g = crate::solver::GcrLow::new(stop, s.number_of_kept_directions, like);
                    if detailed {
                        g = g.recording();
                    }
                    let solved = g.solve(&mut a, m, &mut sol, &rhs);
                    (solved, g.history.take())
                }
                _ => s.solve_with(stop, &mut a, m, &mut sol, &rhs, detailed),
            };
            solving += began.elapsed();
            crate::solver::preconditioner::multigrid::memdiag("solve end");
            if history.is_none() {
                history = recorded;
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
            results.push(result);
            if failed || worst <= tolerance || results.len() > super::MAX_CORRECTIONS {
                break x;
            }
            x_host = Some(x.park()?);
            target_host = Some(r.park()?);
        };
        let (seconds, all) = (solving.as_secs_f64(), start.elapsed().as_secs_f64());
        let work = crate::meter::Counts::now().since(&counted);
        let coarse = match (&cycles, coarse_before) {
            (Some(c), Some(before)) => {
                format!("; {} coarse applications", c.coarse_applications() - before)
            }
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
