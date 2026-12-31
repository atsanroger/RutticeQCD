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

use super::log::{item, StepLog};
use super::mdwf::{
    solve_sources, stall_rounds, Attempt, Built, RightHandSides, SetupLog, SolveRecord, SolveTable,
    Solved, SourceFields,
};
use super::memory_line;
use super::params::{Params, PrecisionType, PreconditionerType, SolverType};
use crate::backend::cuda_bridge::mdwf_backend::OnDevice;
use crate::backend::cuda_bridge::multigrid::top_of;
use crate::backend::cuda_bridge::{
    CudaError, CudaMdwf, DeviceCorrection, DeviceParities, DeviceReal, DeviceSpinor,
};
use crate::fermion::{EoForm, FermionOp, PvRatio, SingleEven};
use crate::field::linear::Watched;
use crate::field::park::{Park, Parked};
use crate::solver::gcr::{STALL_FACTOR, STALL_WINDOW};
use crate::solver::preconditioner::multigrid::{
    memdiag, Cycles, MdwfBackend, MdwfMultigridSettings, Outer,
};
use crate::solver::{Chebyshev, Gcr, SolveError, Solver, Stop};
use crate::{random_fifth, Field, Gauge, Lattice, LinearFn, Parity, Spinor, Vector, C64};
use std::error::Error;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Whether `RUTTICE_CHECKSUM` asks for the checksums of the stages of a run.
fn checksums() -> bool {
    crate::env::checksums()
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
pub(crate) fn memory() -> String {
    let (now, peak) = crate::backend::cuda_bridge::device_memory();
    let gb = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
    format!(
        "{}; device {:.2} GB, peak {:.2} GB",
        memory_line(),
        gb(now),
        gb(peak)
    )
}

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
    /// The even-odd form of the operator that is solved.
    form: EoForm,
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
        let (m_pv, (form, normal)) = (fo.quark_mass_pauli_villars, params.form());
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
            form,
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

type DeviceCycles<'a> = Box<dyn Cycles<DeviceSpinor> + 'a>;

impl Operators<f64> {
    /// The operator the solver works on. Its work fields are made for each product: between
    /// products they would wait beside those of the cycle.
    fn pv_ratio(&self) -> PvRatio<'_, CudaMdwf<f64>, DeviceSpinor> {
        let (d, pv) = self.outer();
        PvRatio::new(d, pv, self.form, &self.even, &self.odd).release_all()
    }

    /// The operator the cycle preconditions, as the setup takes it.
    fn outers(&self) -> [Outer<'_, CudaMdwf<f64>>; 1] {
        let (d, pv) = self.outer();
        [(d, pv, self.form)]
    }

    /// The cycle made of `built`.
    fn cycles(
        &self,
        lat: &Arc<Lattice>,
        built: &Built<OnDevice>,
    ) -> Result<DeviceCycles<'_>, Box<dyn Error>> {
        let backend: &'static OnDevice = &OnDevice;
        backend.cycles(
            self.plain()?,
            &self.outers(),
            lat,
            &built.settings,
            &built.parts,
        )
    }
}

/// `mdwf::solve` on the device: the setup, then the solves of the right-hand sides.
pub(super) fn solve(
    params: &Params,
    file: &Path,
    lat: &Arc<Lattice>,
    u: &Field<f64, Gauge>,
    rhs: RightHandSides,
    out: &mut dyn Write,
) -> Result<Option<Solved>, Box<dyn Error>> {
    let settings = multigrid_settings(params, lat)?;
    let ops = Operators::<f64>::new(params, lat, u, settings.is_some())?;
    let mut log = match &settings {
        Some(_) => Some(SetupLog::begin(out)?),
        None => None,
    };
    let mut built = match (&settings, &mut log) {
        (Some(m), Some(log)) => Some(setup_multigrid(params, file, lat, &ops, m, log, out)?),
        _ => None,
    };

    // The cycle: one for all solves, or with stall rounds made for every solve.
    let stall_rounds = stall_rounds(params, built.as_ref().map(|b| &b.settings));
    if stall_rounds.is_some() && crate::diag::dagger_test() {
        return Err("MultiGrid.Setup.bootstrap_maximum_number_of_rounds: not with the diagnostic RUTTICE_DAGGER_TEST".into());
    }
    let cycles = match (stall_rounds, &built) {
        (None, Some(built)) => Some(ops.cycles(lat, built)?),
        _ => None,
    };
    let mut preconditioner = match stall_rounds {
        Some(max_rounds) => {
            let built = built.take().ok_or("the multigrid was not made")?;
            Preconditioner::Stalling(Box::new(StallRounds::new(&ops, lat, built, max_rounds)?))
        }
        None => fixed_preconditioner(params, lat, &ops, cycles.as_deref())?,
    };
    crate::diag::arm_ghost_modes();

    if let Some(log) = &mut log {
        log.end_line(out)?;
        let lifts = crate::solver::preconditioner::multigrid::Lifts::from_env();
        item(out, "Lifts", format_args!("{lifts:?}"))?;
    }
    let setup = match log {
        Some(log) => Some(log.end(out)?),
        None => None,
    };

    // The diagnostic of the note, instead of the sources.
    if crate::diag::dagger_test() {
        let Preconditioner::Fixed { map: Some(m), .. } = &mut preconditioner else {
            return Err("RUTTICE_DAGGER_TEST needs preconditioner_type MG".into());
        };
        let coarse_applications = || cycles.as_ref().map_or(0, |c| c.coarse_applications());
        crate::diag::dagger_solves(
            params,
            lat,
            ops.outer(),
            (&ops.even, &ops.odd),
            m.as_mut(),
            &coarse_applications,
            out,
        )?;
        return Ok(None);
    }

    let mut solver = DeviceSolver::new(params, lat, &ops, preconditioner)?;
    solver.table.setup = setup;
    solver.table.head(out)?;
    let mut fields = DeviceFields {
        lat,
        op: &ops.op,
        work: ops.op.work(),
        ls: params.fopr.ls(),
    };
    let quark = solve_sources(
        rhs,
        &mut fields,
        |b, label, out| solver.solve(b, label, out),
        out,
    )?;
    let table = solver.table;
    Ok(Some(Solved { table, quark }))
}

// ---------------------------------------------------------------------------------------------
// The setup
// ---------------------------------------------------------------------------------------------

/// What the file asks of the multigrid (all of it on the device, `mdwf_backend::OnDevice`, as in
/// HMC), none without one; refused where the device or several processes cannot do it.
fn multigrid_settings(
    params: &Params,
    lat: &Arc<Lattice>,
) -> Result<Option<MdwfMultigridSettings>, Box<dyn Error>> {
    let (Some(_), Some(mg)) = (params.multigrid(), &params.multigrid) else {
        return Ok(None);
    };
    let m = mg.mdwf_settings(PrecisionType::Single);
    if lat.comm.size() > 1 {
        if let Some(why) = m.refused_on_several(lat.local) {
            return Err(format!("Main.backend cuda_bridge on several processes: {why}").into());
        }
    }
    if !DeviceCorrection::<f64, f32>::supports(&m.cycle)
        || !DeviceCorrection::<f64, f32>::supports(&m.bootstrap.cycle)
    {
        return Err("the coarse solvers of this multigrid are not on the device".into());
    }
    Ok(Some(m))
}

/// The multigrid the file asks for; reported as it is made. `start`: when the run began.
fn setup_multigrid(
    params: &Params,
    file: &Path,
    lat: &Arc<Lattice>,
    ops: &Operators<f64>,
    m: &MdwfMultigridSettings,
    log: &mut SetupLog,
    out: &mut dyn Write,
) -> Result<Built<OnDevice>, Box<dyn Error>> {
    Built::setup(
        &OnDevice,
        params,
        file,
        lat,
        ops.plain()?,
        &ops.outers(),
        m,
        &mut |stage| log.stage(out, stage),
    )
}

/// The preconditioner of the file, the same for all solves; `cycles`: that of the multigrid.
fn fixed_preconditioner<'a>(
    params: &Params,
    lat: &Arc<Lattice>,
    ops: &'a Operators<f64>,
    cycles: Option<&'a (dyn Cycles<DeviceSpinor> + 'a)>,
) -> Result<Preconditioner<'a>, Box<dyn Error>> {
    let map: Option<Box<dyn LinearFn<DeviceSpinor> + 'a>> = match params.solver.preconditioner_type
    {
        PreconditionerType::None => None,
        PreconditionerType::Chebyshev => {
            let c = params.solver.chebyshev_settings();
            let hi = top_of(&mut ops.pv_ratio(), lat, &ops.even, 5, 50)?;
            Some(Box::new(Chebyshev::new(
                ops.pv_ratio(),
                c.number_of_steps,
                hi / c.interval_ratio,
                hi,
                &ops.even,
            )))
        }
        PreconditionerType::Multigrid => Some(cycles.ok_or("the multigrid was not made")?.cycle(0)),
    };
    Ok(Preconditioner::Fixed { map, cycles })
}

// ---------------------------------------------------------------------------------------------
// The solves
// ---------------------------------------------------------------------------------------------

/// What preconditions the solves.
enum Preconditioner<'a> {
    /// The same map for all of them, or none; `cycles`, the multigrid's, count its work.
    Fixed {
        map: Option<Box<dyn LinearFn<DeviceSpinor> + 'a>>,
        cycles: Option<&'a (dyn Cycles<DeviceSpinor> + 'a)>,
    },
    /// The multigrid, improved where GCR stalls.
    Stalling(Box<StallRounds<'a>>),
}

/// `Setup.bootstrap_maximum_number_of_rounds`: where GCR stalls, one more bootstrap round of
/// the kept test vectors, P and the coarse parts made again, and the solve goes on from the
/// solution so far, up to `max_rounds` rounds in all. The cycle is made for every solve from the
/// parts of now.
struct StallRounds<'a> {
    ops: &'a Operators<f64>,
    lat: &'a Arc<Lattice>,
    max_rounds: usize,
    /// Both are there except while `add` replaces them.
    built: Option<Built<OnDevice>>,
    cycles: Option<DeviceCycles<'a>>,
}

impl<'a> StallRounds<'a> {
    fn new(
        ops: &'a Operators<f64>,
        lat: &'a Arc<Lattice>,
        built: Built<OnDevice>,
        max_rounds: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let mut rounds = Self {
            ops,
            lat,
            max_rounds,
            built: None,
            cycles: None,
        };
        rounds.take(built)?;
        Ok(rounds)
    }

    /// The cycles of `built`. Making the cycle once now puts M_c (made with the first cycle,
    /// then kept with the parts) into the time of the setup or of the round.
    fn take(&mut self, built: Built<OnDevice>) -> Result<(), Box<dyn Error>> {
        let cycles = self.ops.cycles(self.lat, &built)?;
        drop(cycles.cycle(0));
        self.cycles = Some(cycles);
        self.built = Some(built);
        Ok(())
    }

    fn cycles(&self) -> &DeviceCycles<'a> {
        self.cycles.as_ref().expect("there between rounds")
    }

    /// The bootstrap rounds done so far.
    fn done(&self) -> usize {
        self.built.as_ref().map_or(0, Built::rounds)
    }

    /// One more round (`Built::one_more_round`), the cycles dropped first: the device holds one
    /// set.
    fn add(&mut self) -> Result<Option<f64>, Box<dyn Error>> {
        self.cycles = None;
        let built = self.built.take().expect("there between rounds");
        let (built, lowest) =
            built.one_more_round(&OnDevice, self.lat, self.ops.plain()?, &self.ops.outers())?;
        self.take(built)?;
        Ok(lowest)
    }
}

/// Solves D ψ = b on the device for `solve_sources`.
struct DeviceSolver<'a> {
    params: &'a Params,
    ops: &'a Operators<f64>,
    /// The operator the solver works on.
    a: PvRatio<'a, CudaMdwf<f64>, DeviceSpinor>,
    preconditioner: Preconditioner<'a>,
    /// Mixed precision (CGNE only): CG in single precision on K†K, K the left Schur factor of
    /// the operator in single precision on the links of `ops.op`, with reliable updates in
    /// double precision each time |r|² has fallen by the second member.
    single: Option<(SingleEven<CudaMdwf<f32>>, f64)>,
    /// The solves so far, for the log.
    table: SolveTable,
}

impl<'a> DeviceSolver<'a> {
    fn new(
        params: &'a Params,
        lat: &Arc<Lattice>,
        ops: &'a Operators<f64>,
        preconditioner: Preconditioner<'a>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut a = ops.pv_ratio();
        // The solvers stop on |D x − b|²/|b|² (one more field on the even sites).
        a.keep_true_residual();
        let single = match params.solver.mixed() {
            Some(drop_sqr) => {
                let mass = params.fopr.mass();
                let mut op32 = CudaMdwf::<f32>::converted_from(&ops.op, params.mdwf_params(mass))?;
                op32.set_alpha(ops.op.alpha());
                Some((SingleEven::new(op32, lat, drop_sqr), drop_sqr))
            }
            None => None,
        };
        Ok(Self {
            params,
            ops,
            a,
            preconditioner,
            single,
            table: SolveTable::default(),
        })
    }

    /// Solves D ψ = b (any number of vectors) and reports it in one line, under `label`.
    ///
    /// The tolerance of the parameter file is on |D x − b|²/|b|²: after the first solve,
    /// corrections D δ = b − D x until it is reached. b, the solution so far and the right-hand
    /// side of a correction wait on the host during the solves.
    fn solve(
        &mut self,
        b: DeviceSpinor,
        label: &str,
        out: &mut dyn Write,
    ) -> Result<DeviceSpinor, Box<dyn Error>> {
        let nv = b.num_vectors();
        let stop = self.params.solver.stop();
        let tolerance = stop.tolerance_sqr;
        let mut bb = vec![0.0; nv];
        b.norm_sqr(&mut bb);
        let b_host = b.park()?;
        let mut x_host: Option<Parked<DeviceSpinor>> = None;
        let mut target_host: Option<Parked<DeviceSpinor>> = None;
        let mut rr = vec![0.0; nv];
        let mut record = SolveRecord::begin();
        let x = loop {
            let target = DeviceSpinor::restore(target_host.as_ref().unwrap_or(&b_host))?;
            let first = record.results.is_empty();
            let stop = match first {
                true => stop,
                false => Stop {
                    tolerance_sqr: super::correction_tolerance(tolerance, &rr, &bb),
                    ..stop
                },
            };
            let (delta, attempt) = self.solve_once(target, stop, &mut record, label, out)?;
            let x = match x_host.take() {
                None => delta,
                Some(h) => {
                    let mut x = DeviceSpinor::unpark(h)?;
                    x.axpy(&vec![C64::new(1.0, 0.0); nv], &delta);
                    drop(delta);
                    x
                }
            };
            let r = self.residual(&x, &b_host)?;
            r.norm_sqr(&mut rr);
            record.worst = rr.iter().zip(&bb).fold(0.0_f64, |m, (r, b)| m.max(r / b));

            let reached = record.worst <= tolerance;
            let failed = attempt.result.is_err();
            let steps = match &attempt.result {
                Ok(i) | Err(SolveError::NotConverged(i)) => i.iterations,
                _ => 0,
            };
            record.results.push(attempt.result);
            let more = !reached && attempt.stalled && self.may_add_round();
            if !more && (failed || reached || record.out_of_corrections()) {
                if crate::diag::residual_parts() {
                    let x_host = x.park()?;
                    residual_parts(&self.ops.op, r, out)?;
                    break DeviceSpinor::unpark(x_host)?;
                }
                break x;
            }
            x_host = Some(x.park()?);
            target_host = Some(r.park()?);
            if more {
                self.add_round(&mut record, steps, label, out)?;
            }
        };
        let coarse = match &self.preconditioner {
            Preconditioner::Fixed { cycles: None, .. } => None,
            // Counted for the vectors of a solve together.
            _ => Some(record.coarse_applications / nv),
        };
        self.table.row(out, label, record, nv, coarse, tolerance)?;
        Ok(x)
    }

    /// One run of the solver on D δ = `target`: δ for the plain operator, and how it ended.
    /// `label` names the right-hand sides in the log.
    fn solve_once(
        &mut self,
        target: DeviceSpinor,
        stop: Stop,
        record: &mut SolveRecord,
        label: &str,
        out: &mut dyn Write,
    ) -> Result<(DeviceSpinor, Attempt), Box<dyn Error>> {
        memdiag("solve start");
        let mut rhs = self.ops.even.zeros_with(target.num_vectors());
        self.a.right_hand_side(&DeviceParities, &mut rhs, &target);
        let target = target.park()?;
        let mut sol = rhs.zeros_like();
        memdiag("solve rhs and solution");
        let steps = match &self.preconditioner {
            Preconditioner::Fixed { cycles, .. } => cycles.as_ref().and_then(|c| c.coarse_steps()),
            Preconditioner::Stalling(rounds) => rounds.cycles().coarse_steps(),
        };
        let log = StepLog::new(self.params, label, record.corrections(), steps, out);
        let (applied, began) = (self.coarse_applications(), Instant::now());
        let attempt = self.krylov(stop, &mut sol, &rhs, log);
        record.solving += began.elapsed();
        record.coarse_applications += self.coarse_applications() - applied;
        memdiag("solve end");
        if record.results.is_empty() {
            checksum_line(out, &format!("the solution of {label}"), || sol.checksum())?;
        }

        // δ^(α), then δ = Q δ^(α), the correction for the plain operator.
        let op = &self.ops.op;
        let target = DeviceSpinor::unpark(target)?;
        let mut delta = target.zeros_like();
        self.a.solution(&DeviceParities, &mut delta, &sol, &target);
        drop((rhs, sol, target));
        if op.alpha() != 1.0 {
            let mut plain = delta.zeros_like();
            op.mult_q(&mut plain, &delta, false);
            delta = plain;
        }
        Ok((delta, attempt))
    }

    /// The solver of the file on Ã `sol` = `rhs`, with its preconditioner.
    fn krylov(
        &mut self,
        stop: Stop,
        sol: &mut DeviceSpinor,
        rhs: &DeviceSpinor,
        mut log: StepLog<'_>,
    ) -> Attempt {
        let mut a = Watched {
            a: &mut self.a,
            step: |iteration, relative: &[f64]| log.step(iteration, relative),
        };
        let s = &self.params.solver;
        let attempt = match (&mut self.preconditioner, &mut self.single) {
            (Preconditioner::Stalling(rounds), _) => {
                let mut cycle = rounds.cycles().cycle(0);
                let mut gcr = Gcr::new(stop, s.number_of_kept_directions)
                    .stalling(STALL_WINDOW, STALL_FACTOR);
                let result = gcr.solve(&mut a, Some(cycle.as_mut()), sol, rhs);
                Attempt {
                    result,
                    stalled: gcr.stalled,
                }
            }
            (_, Some((single, drop_sqr))) if s.solver_type == SolverType::Cg => Attempt {
                result: single.reliable_normal(&mut a, sol, rhs, stop, *drop_sqr),
                stalled: false,
            },
            (Preconditioner::Fixed { map, .. }, _) => {
                let m = map
                    .as_mut()
                    .map(|m| m.as_mut() as &mut dyn LinearFn<DeviceSpinor>);
                let ritz = crate::diag::ritz();
                let result = if ritz > 0 {
                    let mut gcr = Gcr::new(stop, s.number_of_kept_directions);
                    gcr.ritz = Some((ritz, Vector::keep));
                    gcr.solve(&mut a, m, sol, rhs)
                } else {
                    s.solve_with(stop, &mut a, m, sol, rhs)
                };
                Attempt {
                    result,
                    stalled: false,
                }
            }
        };
        log.coarse_solves();
        attempt
    }

    /// b − D x by the plain operator on the whole lattice, with three fields there.
    fn residual(
        &self,
        x: &DeviceSpinor,
        b_host: &Parked<DeviceSpinor>,
    ) -> Result<DeviceSpinor, Box<dyn Error>> {
        let b = DeviceSpinor::restore(b_host)?;
        let mut r = b.zeros_like();
        self.ops.op.mult_plain(&mut r, x);
        r.aypx(&vec![C64::new(-1.0, 0.0); b.num_vectors()], &b);
        Ok(r)
    }

    /// Applications of the coarse operators by the multigrid so far.
    fn coarse_applications(&self) -> usize {
        match &self.preconditioner {
            Preconditioner::Fixed { cycles, .. } => {
                cycles.as_ref().map_or(0, |c| c.coarse_applications())
            }
            Preconditioner::Stalling(rounds) => rounds.cycles().coarse_applications(),
        }
    }

    fn may_add_round(&self) -> bool {
        match &self.preconditioner {
            Preconditioner::Fixed { .. } => false,
            Preconditioner::Stalling(rounds) => rounds.done() < rounds.max_rounds,
        }
    }

    /// One more bootstrap round after a solve that stalled at step `steps`, and its line.
    fn add_round(
        &mut self,
        record: &mut SolveRecord,
        steps: usize,
        label: &str,
        out: &mut dyn Write,
    ) -> Result<(), Box<dyn Error>> {
        let Preconditioner::Stalling(rounds) = &mut self.preconditioner else {
            return Ok(());
        };
        let t = Instant::now();
        let lowest = rounds.add()?;
        record.added += 1;
        record.adding += t.elapsed().as_secs_f64();
        writeln!(
            out,
            "  {label}: GCR stalled after {steps} iterations at |Dx−b|²/|b|² {:.1e}: bootstrap round {}, lowest Ritz value of Ã†Ã {:.3e}; {:.0} s; {}",
            record.worst,
            rounds.done(),
            lowest.unwrap_or(f64::NAN),
            t.elapsed().as_secs_f64(),
            memory()
        )?;
        Ok(())
    }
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

/// `RUTTICE_RESIDUAL_PARTS=1`: what the residual r of a solve is made of.
fn residual_parts(
    op: &CudaMdwf<f64>,
    r: DeviceSpinor,
    out: &mut dyn Write,
) -> Result<(), Box<dyn Error>> {
    use crate::fermion::Variant;
    type Single = crate::backend::cuda_bridge::DeviceSpinor<f32>;
    let mut d = CudaMdwf::<f32>::converted_from(op, *op.params())?;
    d.set_alpha(1.0);
    let norm = |v: &Single| {
        let mut n = [0.0];
        v.norm_sqr(&mut n);
        n[0].sqrt()
    };
    let unit = |v: &mut Single| {
        let n = norm(v);
        v.scale(&[1.0 / n]);
        n
    };
    let times = |v: &Single, variant: Variant| {
        let mut w = v.zeros_like();
        d.mult(&mut d.work(), &mut w, v, variant);
        w
    };
    // (D†D)⁻¹ b by CG.
    let inverse = |b: &Single| {
        let one = C64::new(1.0, 0.0);
        let (mut x, mut res, mut p) = (b.zeros_like(), b.zeros_like(), b.zeros_like());
        res.copy_from(b);
        p.copy_from(b);
        let start = norm(b).powi(2);
        let (mut rr, mut steps) = (start, 0);
        while rr > 1e-4 * start && steps < 20000 {
            let q = times(&times(&p, Variant::D), Variant::Dagger);
            let mut pq = [C64::new(0.0, 0.0)];
            p.dot(&q, &mut pq);
            let a = rr / pq[0].re;
            x.axpy(&[one.scale(a)], &p);
            res.axpy(&[one.scale(-a)], &q);
            let new = norm(&res).powi(2);
            p.aypx(&[one.scale(new / rr)], &res);
            rr = new;
            steps += 1;
        }
        (x, steps, (rr / start).sqrt())
    };
    let mut r32 = r.in_single()?;
    drop(r);
    unit(&mut r32);
    let (mut e, steps_e, left_e) = inverse(&times(&r32, Variant::Dagger));
    let e_size = unit(&mut e);
    let (u, steps_l, left_l) = inverse(&e);
    let mut l = times(&u, Variant::D);
    drop(u);
    unit(&mut l);
    let low = |v: &Single, variant| norm(&times(v, variant));
    writeln!(
        out,
        "  residual parts: |r|/|D⁻¹ r| {:.3e}; |D e|/|e| {:.3e} ({steps_e} steps, {left_e:.0e}); |D† l|/|l| {:.3e} ({steps_l} steps, {left_l:.0e})",
        1.0 / e_size,
        low(&e, Variant::D),
        low(&l, Variant::Dagger),
    )?;
    crate::diag::LAST_BASIS.with(|b| -> Result<(), Box<dyn Error>> {
        let b = b.borrow();
        let Some(basis) = b.as_ref() else {
            return Ok(());
        };
        let outside = |v: &Single| {
            let mut c = basis.coarse_field::<f32>(1);
            basis.restrict(&mut c, v);
            let mut inside = [0.0];
            c.norm_sqr(&mut inside);
            1.0 - inside[0] / norm(v).powi(2)
        };
        // P_q coarsens D_B: its solutions are B5⁻¹ P_q c, so B5 e is to lie in P_q.
        let mut right = e.zeros_like();
        match basis.coarsens_d_b() {
            true => d.apply_b5(&mut right, &e),
            false => right.copy_from(&e),
        }
        writeln!(
            out,
            "  residual parts: outside the coarse space: r {:.4e}, e {:.4e}, l {:.4e}",
            outside(&r32),
            outside(&right),
            outside(&l)
        )?;
        Ok(())
    })?;
    for (name, v) in [("r", &r32), ("e", &e), ("l", &l)] {
        let host = v.to_host()?;
        let ls = op.params().ls;
        let mut profile = vec![[0.0f64; 2]; ls];
        for spinor in host.as_slice().chunks_exact(24 * ls) {
            for (s_5th, w) in spinor.chunks_exact(24).enumerate() {
                for c in 0..12 {
                    profile[s_5th][0] += (w[c] + w[12 + c]).powi(2) / 2.0;
                    profile[s_5th][1] += (w[c] - w[12 + c]).powi(2) / 2.0;
                }
            }
        }
        let line = |k: usize| {
            profile
                .iter()
                .map(|p| format!("{:.1e}", p[k]))
                .collect::<Vec<_>>()
                .join(" ")
        };
        writeln!(out, "  residual parts: {name} over s, γ5 = +: {}", line(0))?;
        writeln!(out, "  residual parts: {name} over s, γ5 = −: {}", line(1))?;
    }
    Ok(())
}
