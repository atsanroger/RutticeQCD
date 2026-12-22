//! A Wilson or clover run: the gauge configuration (fixed and smeared if asked), the
//! propagators of the quarks by the solver chosen (on the whole lattice or on the even sites,
//! with or without the multigrid, the fields in the usual layout or in blocks of sites), the
//! meson correlators of every pair of quarks, and the report.

use super::log::{block, item, Performance, StepLog};
use super::*;
use crate::field::linear::Watched;
use std::cell::RefCell;
use std::ops::Deref;

/// The solver of the file, and where its steps go.
#[derive(Clone, Copy)]
pub(super) struct Asked<'a> {
    solver: &'a SolverConfig,
    steps: &'a dyn Fn(usize, &[f64]),
}

impl Deref for Asked<'_> {
    type Target = SolverConfig;
    fn deref(&self) -> &SolverConfig {
        self.solver
    }
}

/// What happened when one quark's propagator was computed.
#[derive(Debug, Clone)]
pub struct SolveReport {
    /// 1-based index of the quark in the parameter file.
    pub quark: usize,
    pub iterations: usize,
    pub restarts: usize,
    /// Worst |D S - b|^2 / |b|^2 over the twelve right-hand sides, from the full operator.
    pub worst_residual_sqr: f64,
    pub seconds: f64,
    /// What the solve did (`meter`).
    pub work: crate::meter::Counts,
    /// The peak memory of the process so far, in GB (where the system reports it).
    pub(crate) peak_memory_gb: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Correlator {
    /// 1-based indices of the two quarks.
    pub quarks: (usize, usize),
    pub channel: String,
    /// One value per time slice.
    pub values: Vec<C64>,
}

#[derive(Debug, Clone)]
pub struct Report {
    /// Processes per direction.
    pub grid: [usize; NDim],
    pub plaquette: f64,
    /// The plaquette of the gauge-smeared links the operators are made of, if smeared.
    pub plaquette_smeared: Option<f64>,
    /// Sweeps the gauge fixing took, if the parameter file asked for it.
    pub gauge_fixing_sweeps: Option<usize>,
    pub solves: Vec<SolveReport>,
    /// The solves of the sequential sources of `Measure.three_point`.
    pub sequential_solves: Vec<SolveReport>,
    pub correlators: Vec<Correlator>,
}

/// The process grid to use: the one asked for if it fits, otherwise one chosen here.
fn process_grid(config: &Config, processes: usize) -> Result<[usize; NDim], CliError> {
    grid_for(config.lattice, config.process_grid, processes)
}

/// Checks that do not need the gauge configuration.
pub(super) fn validate(config: &Config, grid: [usize; NDim]) -> Result<Vec<String>, CliError> {
    let local: [usize; NDim] = core::array::from_fn(|mu| config.lattice[mu] / grid[mu]);
    if config.solver.even_odd && local.iter().any(|l| l % 2 != 0) {
        return if grid == [1; NDim] {
            invalid(format!(
                "Solver.operator_type Even_odd needs even lattice extents, got {:?}; use operator_type : Lexical",
                config.lattice
            ))
        } else {
            Err(CliError::Grid(format!(
                "Solver.operator_type Even_odd needs even extents on every process, but {grid:?} \
                 gives {local:?}; set Main.grid_size or use operator_type : Lexical"
            )))
        };
    }
    if config.quark.is_empty() {
        return invalid("at least one quark is needed".to_string());
    }
    if config.quark.len() > 9 {
        return invalid("at most nine quarks are supported".to_string());
    }
    if let Some(fixing) = &config.gauge.fixing {
        let p = fixing.coulomb_params();
        if config.lattice.iter().any(|l| l % 2 != 0) {
            return invalid(format!(
                "gauge fixing needs even lattice extents, got {:?}",
                config.lattice
            ));
        }
        if p.tolerance_sqr.is_nan()
            || p.tolerance_sqr <= 0.0
            || p.overrelaxation.is_nan()
            || p.overrelaxation <= 0.0
            || p.measure_interval == 0
            || p.reset_interval == 0
        {
            return invalid(
                "GaugeFixing: convergence_criterion_squared, overrelaxation_parameter, \
                 interval_of_measurement and iteration_to_reset must be positive"
                    .to_string(),
            );
        }
        // A reset uses the violation measured at the same sweep.
        if !p.reset_interval.is_multiple_of(p.measure_interval) {
            return invalid(format!(
                "GaugeFixing.iteration_to_reset ({}) must be a multiple of \
                 interval_of_measurement ({}), or no reset would happen",
                p.reset_interval, p.measure_interval
            ));
        }
    }
    if let Some(mg) = &config.solver.multigrid {
        validate_multigrid(config, mg, grid)?;
    }
    validate_simd(config, grid, local)?;
    let tolerance = config.solver.tolerance_squared;
    if tolerance.is_nan() || tolerance <= 0.0 || config.solver.max_iterations == 0 {
        return invalid(
            "Solver.convergence_criterion_squared and the numbers of iterations must be positive"
                .to_string(),
        );
    }
    for (i, q) in config.quark.iter().enumerate() {
        let position = match q.source {
            SourceConfig::Point { position } | SourceConfig::Exponential { position, .. } => {
                position
            }
        };
        if (0..NDim).any(|mu| position[mu] >= config.lattice[mu]) {
            return invalid(format!(
                "quark {}: source position {position:?} is outside the lattice {:?}",
                i + 1,
                config.lattice
            ));
        }
    }
    let channels = match &config.measure.channels {
        ChannelsConfig::All => CHANNELS.iter().map(|c| c.to_string()).collect(),
        ChannelsConfig::List(list) => list.clone(),
    };
    for name in &channels {
        if channel::<Dirac>(name).is_none() {
            return invalid(format!(
                "unknown channel {name:?}; known channels: {}",
                CHANNELS.join(", ")
            ));
        }
    }
    validate_measure(config)?;
    Ok(channels)
}

/// The names `Measure.three_point.currents` takes besides `conserved_V4`.
const CURRENTS: [&str; 10] = ["S", "P", "V1", "V2", "V3", "V4", "A1", "A2", "A3", "A4"];

/// The local current of a name of `CURRENTS`: 1, γ5, γ_μ, γ_μ γ5.
fn current_gamma(name: &str) -> Option<Gamma> {
    let (g, g5) = (Dirac::GAMMA, Dirac::GAMMA5);
    let mu = |s: &str| {
        s.parse::<usize>()
            .ok()
            .filter(|m| (1..=4).contains(m))
            .map(|m| m - 1)
    };
    match name {
        "S" => Some(g[3].mul(&g[3])),
        "P" => Some(g5),
        _ if name.starts_with('V') => mu(&name[1..]).map(|m| g[m]),
        _ if name.starts_with('A') => mu(&name[1..]).map(|m| g[m].mul(&g5)),
        _ => None,
    }
}

/// The quarks the proton and the three-point functions take: u = quark 1, d = quark 2 (quark
/// 1 when there is one), as indices.
fn u_and_d(config: &Config) -> (usize, usize) {
    (0, usize::from(config.quark.len() > 1))
}

fn source_position(q: &QuarkConfig) -> [usize; NDim] {
    match q.source {
        SourceConfig::Point { position } | SourceConfig::Exponential { position, .. } => position,
    }
}

/// Checks on `Measure.proton` and `Measure.three_point`.
fn validate_measure(config: &Config) -> Result<(), CliError> {
    let m = &config.measure;
    if !m.momenta.is_empty() {
        // The phase e^{+i p·(x − x0)} needs one source position x0 for every pair.
        let first = source_position(&config.quark[0]);
        if let Some(k) = config
            .quark
            .iter()
            .position(|q| source_position(q) != first)
        {
            return invalid(format!(
                "Measure.momenta: the momenta are taken from one source position, but quark {} has its source at {:?} and quark 1 at {first:?}",
                k + 1,
                source_position(&config.quark[k])
            ));
        }
    }
    if !(m.proton || m.three_point.is_some()) {
        return Ok(());
    }
    let (u, d) = u_and_d(config);
    let (pu, pd) = (
        source_position(&config.quark[u]),
        source_position(&config.quark[d]),
    );
    if pu != pd {
        return invalid(format!(
            "Measure: the proton and three_point need the sources of quark 1 and quark 2 at one place, not {pu:?} and {pd:?}"
        ));
    }
    let Some(t) = &m.three_point else {
        return Ok(());
    };
    let nt = config.lattice[3];
    if t.t_sink == 0 || t.t_sink >= nt {
        return invalid(format!(
            "Measure.three_point.t_sink is the distance from the source in time, between 1 and {}, not {}",
            nt - 1,
            t.t_sink
        ));
    }
    if t.sink != "proton_upper" && channel::<Dirac>(&t.sink).is_none() {
        return invalid(format!(
            "Measure.three_point.sink {:?}: a meson channel ({}) or proton_upper",
            t.sink,
            CHANNELS.join(", ")
        ));
    }
    if t.currents.is_empty() || t.momenta.is_empty() {
        return invalid("Measure.three_point: currents and momenta must not be empty".into());
    }
    for c in &t.currents {
        if c != "conserved_V4" && current_gamma(c).is_none() {
            return invalid(format!(
                "Measure.three_point.currents: unknown current {c:?}; known: {}, conserved_V4",
                CURRENTS.join(", ")
            ));
        }
    }
    Ok(())
}

/// Checks on the SIMD lanes (`Main.simd_lanes`) that do not need the gauge configuration.
fn validate_simd(
    config: &Config,
    grid: [usize; NDim],
    local: [usize; NDim],
) -> Result<(), CliError> {
    let lanes = config.solver.simd;
    if lanes == 1 {
        return Ok(());
    }
    if !SIMD_WIDTHS.contains(&lanes) {
        return invalid(format!(
            "Main.simd_lanes must be one of {SIMD_WIDTHS:?}, not {lanes}"
        ));
    }
    // On several processes it is the part of the lattice on one process that is cut.
    let on_one = if grid == [1; NDim] {
        String::new()
    } else {
        format!(" on each process (Main.grid_size {grid:?})")
    };
    let Some(blocks) = Blocks::new(local, lanes) else {
        return invalid(format!(
            "Main.simd_lanes {lanes}: the lattice {local:?}{on_one} cannot be halved often enough \
             to give {lanes} equal parts"
        ));
    };
    if config.solver.even_odd && blocks.even_odd_index().is_none() {
        return invalid(format!(
            "Main.simd_lanes {lanes} with operator_type Even_odd: the lattice {local:?}{on_one} is \
             cut into {lanes} parts of extents {:?}, which must all be even; use fewer lanes or \
             operator_type : Lexical",
            blocks.reduced()
        ));
    }
    Ok(())
}

/// The numbers of SIMD lanes that `run_on` has an operator for.
const SIMD_WIDTHS: [usize; 3] = [2, 4, 8];

type Spinors<L> = Field<f64, Spinor, Lexical, L>;

/// Solve D S = b for the right-hand sides of `b`, the way the parameter file asks, for any kind
/// of field: `split` is how it splits into its parities (for the even-odd solve), `m` a
/// preconditioner of D and `m_even` one of its Schur complement on the even sites.
pub(super) fn solve_as_asked<X, E, F, P>(
    op: &F,
    split: Option<&P>,
    b: &X,
    solver: Asked<'_>,
    m: Option<&mut dyn LinearFn<X>>,
    m_even: Option<&mut dyn LinearFn<E>>,
) -> Result<(X, SolveInfo), SolveError>
where
    X: Vector,
    E: Vector,
    F: FermionOp<X> + EvenOdd<E>,
    P: SplitParity<X, E>,
{
    let stop = Stop {
        tolerance_sqr: solver.tolerance_squared,
        max_iterations: solver.max_iterations,
        max_restarts: solver.max_restarts,
    };
    let mut s = b.zeros_like();
    let step = solver.steps;
    let info = match (solver.even_odd, solver.kind) {
        (true, kind) => {
            let split = split.expect("even extents were checked when the file was read");
            solve_even_odd(op, split, &mut s, b, |schur, x_e, rhs| {
                let schur = &mut Watched { a: schur, step };
                match kind {
                    SolverKind::CgNormal => solve_cgne(&mut Cg::new(stop), schur, x_e, rhs),
                    SolverKind::Bicgstab => BiCgStab::new(stop).solve(schur, m_even, x_e, rhs),
                    SolverKind::Fgmres => Fgmres::new(stop).solve(schur, m_even, x_e, rhs),
                }
            })?
        }
        (false, kind) => {
            let a = &mut Bound::new(op, Variant::D);
            let d = &mut Watched { a, step };
            match kind {
                SolverKind::CgNormal => solve_cgne(&mut Cg::new(stop), d, &mut s, b)?,
                SolverKind::Bicgstab => BiCgStab::new(stop).solve(d, m, &mut s, b)?,
                SolverKind::Fgmres => Fgmres::new(stop).solve(d, m, &mut s, b)?,
            }
        }
    };
    Ok((s, info))
}

/// `solve_as_asked` for fields on the CPU, with a preconditioner `m` of D: for the even-odd
/// solve it is used on the even sites (`OnParity`).
fn propagator<L, F>(
    op: &F,
    index: Option<&EvenOddIndex>,
    b: &Spinors<L>,
    solver: Asked<'_>,
    m: Option<&mut dyn LinearFn<Spinors<L>>>,
) -> Result<(Spinors<L>, SolveInfo), SolveError>
where
    L: Layout,
    F: FermionOp<Spinors<L>> + EvenOdd<Field<f64, Spinor, Half, L>>,
{
    if !solver.even_odd {
        return solve_as_asked(op, index, b, solver, m, None);
    }
    let index = index.expect("even extents were checked when the file was read");
    let mut on_even = m.map(|m| OnParity::new(m, index, b));
    let m_even = on_even
        .as_mut()
        .map(|m| m as &mut dyn LinearFn<Field<f64, Spinor, Half, L>>);
    solve_as_asked(op, Some(index), b, solver, None, m_even)
}

/// Solve for one quark with `op`, building the multigrid preconditioner first when the parameter
/// file asks for one.
fn solve_quark<D, D32>(
    lat: &Arc<Lattice>,
    op: &WilsonOp<f64, Dirac, D>,
    single: impl FnOnce() -> Result<WilsonOp<f32, Dirac, D32>, GaugeError>,
    b: &V,
    solver: Asked<'_>,
    quark: usize,
) -> Result<(f64, V, SolveInfo), CliError>
where
    D: DiagTerm<f64>,
    D32: DiagTerm<f32>,
{
    let setup_failed = |e| CliError::Multigrid { quark, source: e };
    let index = op.even_odd_index().map(|index| &**index);
    let solved = match &solver.multigrid {
        None => propagator(op, index, b, solver, None),
        Some(mg) => match mg.precision {
            Precision::Double => {
                let mut m =
                    Multigrid::new(op, lat, &mg.params(solver.even_odd)).map_err(setup_failed)?;
                propagator(op, index, b, solver, Some(&mut m))
            }
            Precision::Single => {
                let op32 = single().map_err(|e| CliError::Operator { quark, source: e })?;
                let m32 = Multigrid::new(&op32, lat, &mg.params(solver.even_odd))
                    .map_err(setup_failed)?;
                let like = Field::<f32, Spinor>::spinor(lat, b.num_vectors());
                let mut m = Convert::new(m32, &like);
                // Bound to a name so that the preconditioner, which borrows op32, is dropped
                // before op32 is.
                #[allow(clippy::let_and_return)]
                let solved = propagator(op, index, b, solver, Some(&mut m));
                solved
            }
        },
    };
    let (s, info) = solved.map_err(|e| CliError::Solve { quark, source: e })?;
    Ok((worst_residual(op, &s, b), s, info))
}

/// Checks on the multigrid section that do not need the gauge configuration.
fn validate_multigrid(
    config: &Config,
    mg: &MultigridConfig,
    grid: [usize; NDim],
) -> Result<(), CliError> {
    // The cycle is not a fixed linear map: the outer solver must be a flexible one.
    if !matches!(
        config.solver.kind,
        SolverKind::Fgmres | SolverKind::Bicgstab
    ) {
        return invalid(
            "the multigrid needs a flexible solver: Solver.solver_type BiCGStab or FGMRES"
                .to_string(),
        );
    }
    // A block may not be split between processes.
    let local: [usize; NDim] = core::array::from_fn(|mu| config.lattice[mu] / grid[mu]);
    if (0..NDim).any(|mu| mg.block[mu] == 0 || !local[mu].is_multiple_of(mg.block[mu])) {
        return invalid(format!(
            "MultiGrid_Level1.block_size {:?} must divide the lattice {local:?} on one process",
            mg.block
        ));
    }
    // Six complex components per chirality and site.
    let aggregate_dim = 6 * mg.block.iter().product::<usize>();
    if mg.test_vectors == 0 || mg.test_vectors > aggregate_dim {
        return invalid(format!(
            "MultiGrid_Level1.number_of_test_vectors must be between 1 and {aggregate_dim} for blocks of {:?}",
            mg.block
        ));
    }
    let smoother_tolerance = mg.smoother_tolerance_squared;
    if smoother_tolerance.is_nan() || smoother_tolerance < 0.0 || mg.smoother_iterations == 0 {
        return invalid(
            "MultiGrid.Smoother: number_of_steps must be positive and convergence_criterion_squared not negative"
                .to_string(),
        );
    }
    let tolerance = mg.coarse_tolerance_squared;
    if tolerance.is_nan() || tolerance <= 0.0 || mg.coarse_max_iterations == 0 {
        return invalid(
            "MultiGrid_Level1.Coarse_Solver_D: convergence_criterion_squared and maximum_number_of_iteration must be positive"
                .to_string(),
        );
    }
    Ok(())
}

/// `solve_quark` with the fields in blocks of `W` sites (`Main.backend : simd`).
#[allow(clippy::too_many_arguments)]
fn solve_quark_simd<D: DiagTerm<f64>, D32: DiagTerm<f32>, const W: usize>(
    op: Option<WilsonOp<f64, Dirac, D, Aosoa<W>>>,
    sites: impl FnOnce() -> Result<WilsonOp<f64, Dirac, D>, GaugeError>,
    single: impl FnOnce() -> Result<WilsonOp<f32, Dirac, D32>, GaugeError>,
    u: &Field<f64, Gauge>,
    b: &V,
    solver: Asked<'_>,
    quark: usize,
) -> Result<(f64, V, SolveInfo), CliError>
where
    f64: LaneOf<W>,
{
    let mut op = op.expect("that the lattice can be cut was checked when the file was read");
    op.set_gauge(u)
        .map_err(|e| CliError::Operator { quark, source: e })?;
    let lat = b.lattice();
    let mut rhs = Spinors::<Aosoa<W>>::with_shape(lat, NColorSpinorReals, 1, NUM_SOURCES, 1);
    rhs.convert_from(b);
    let index = op.even_odd_index().map(|index| &**index);
    let setup_failed = |e| CliError::Multigrid { quark, source: e };
    let operator_failed = |e| CliError::Operator { quark, source: e };
    let solved = match &solver.multigrid {
        None => propagator(&op, index, &rhs, solver, None),
        Some(mg) => match mg.precision {
            Precision::Double => {
                let op_sites = sites().map_err(operator_failed)?;
                let m = Multigrid::new(&op_sites, lat, &mg.params(solver.even_odd))
                    .map_err(setup_failed)?;
                let mut m = Convert::new(m, &V::spinor(lat, NUM_SOURCES));
                #[allow(clippy::let_and_return)]
                let solved = propagator(&op, index, &rhs, solver, Some(&mut m));
                solved
            }
            Precision::Single => {
                let op32 = single().map_err(operator_failed)?;
                let m = Multigrid::new(&op32, lat, &mg.params(solver.even_odd))
                    .map_err(setup_failed)?;
                let mut m = Convert::new(m, &Field::<f32, Spinor>::spinor(lat, NUM_SOURCES));
                #[allow(clippy::let_and_return)]
                let solved = propagator(&op, index, &rhs, solver, Some(&mut m));
                solved
            }
        },
    };
    let (blocks, info) = solved.map_err(|e| CliError::Solve { quark, source: e })?;
    let mut s = b.zeros_like();
    s.convert_from(&blocks);
    Ok((worst_residual(&op, &blocks, &rhs), s, info))
}

/// Worst |D S - b|^2 / |b|^2 over the right-hand sides, using the full operator.
pub(super) fn worst_residual<X: Vector, F: FermionOp<X>>(op: &F, s: &X, b: &X) -> f64 {
    let mut r = b.zeros_like();
    Bound::new(op, Variant::D).mult(&mut r, s);
    r.scale(&[-1.0; NUM_SOURCES]);
    r.axpy(&[C64::new(1.0, 0.0); NUM_SOURCES], b);
    let (mut rr, mut bb) = ([0.0; NUM_SOURCES], [0.0; NUM_SOURCES]);
    r.norm_sqr(&mut rr);
    b.norm_sqr(&mut bb);
    rr.iter().zip(&bb).fold(0.0f64, |m, (r, b)| m.max(r / b))
}

/// The lines of the solves in the log.
struct SolveLog<'o> {
    out: &'o mut dyn Write,
    level: params::VerboseLevel,
    /// The solve that comes: `quark 1`, `seq 1`.
    label: String,
}

impl SolveLog<'_> {
    fn head(&mut self) -> std::io::Result<()> {
        block(self.out, "Solve")?;
        writeln!(
            self.out,
            "  {:<13} {:>5} {:>8}   {:>15} {:>10}   Status",
            "Source", "Iter", "Restarts", "|Dx-b|^2/|b|^2", "Time (s)"
        )
    }

    fn row(&mut self, s: &SolveReport) -> std::io::Result<()> {
        writeln!(
            self.out,
            "  {:<13} {:>5} {:>8}   {:>15.2e} {:>10.2}   OK",
            self.label, s.iterations, s.restarts, s.worst_residual_sqr, s.seconds
        )?;
        self.out.flush()
    }
}

/// The propagator of quark `quark` (1-based; its parameters `q`) from the sources `b`, by the
/// solver, backend and multigrid of the file, and its worst residual.
fn solve_one(
    config: &Config,
    lat: &Arc<Lattice>,
    u: &Field<f64, Gauge>,
    q: &QuarkConfig,
    b: &V,
    quark: usize,
    log: &mut SolveLog<'_>,
) -> Result<(f64, V, SolveInfo), CliError> {
    let name = match config.solver.kind {
        SolverKind::CgNormal => "CGNE",
        SolverKind::Bicgstab => "BiCGStab",
        SolverKind::Fgmres => "FGMRES",
    };
    let name = format!("{} {name}", log.label);
    let steps = RefCell::new(StepLog::named(name, log.level, None, &mut *log.out));
    let steps = |iteration: usize, relative: &[f64]| steps.borrow_mut().step(iteration, relative);
    let solver = Asked {
        solver: &config.solver,
        steps: &steps,
    };
    // The number of sites per block is part of the type of the operator: one call for each
    // number of SIMD lanes.
    macro_rules! in_blocks {
        ($operator:ident, $sites:ident, $params:expr) => {{
            let make = || {
                let mut op = $sites::<f64>::new(&lat, $params);
                op.set_gauge(&u).map(|()| op)
            };
            let single = || {
                let mut op = $sites::<f32>::new(&lat, $params);
                op.set_gauge(&u).map(|()| op)
            };
            match config.solver.simd {
                2 => solve_quark_simd(
                    $operator::<f64, 2>::new(&lat, $params),
                    make,
                    single,
                    &u,
                    &b,
                    solver,
                    quark,
                )?,
                4 => solve_quark_simd(
                    $operator::<f64, 4>::new(&lat, $params),
                    make,
                    single,
                    &u,
                    &b,
                    solver,
                    quark,
                )?,
                8 => solve_quark_simd(
                    $operator::<f64, 8>::new(&lat, $params),
                    make,
                    single,
                    &u,
                    &b,
                    solver,
                    quark,
                )?,
                lanes => unreachable!("{lanes} SIMD lanes were refused by validate"),
            }
        }};
    }
    // The two fermion types differ only in the operator that is built; everything after
    // that is the same generic code.
    let solved = match q.fermion {
        #[cfg(feature = "cuda-bridge")]
        FermionConfig::Wilson { kappa, boundary } if config.solver.cuda_bridge => {
            let params = WilsonParams {
                kappa,
                boundary: boundary.map(Into::into),
            };
            wilson_cuda::wilson(lat, params, u, b, solver, quark)?
        }
        #[cfg(feature = "cuda-bridge")]
        FermionConfig::Clover {
            kappa,
            csw,
            boundary,
        } if config.solver.cuda_bridge => {
            let params = CloverParams {
                kappa,
                csw,
                boundary: boundary.map(Into::into),
            };
            wilson_cuda::clover(lat, params, u, b, solver, quark)?
        }
        FermionConfig::Wilson { kappa, boundary } if config.solver.simd > 1 => {
            let params = WilsonParams {
                kappa,
                boundary: boundary.map(Into::into),
            };
            in_blocks!(WilsonSimd, Wilson, params)
        }
        FermionConfig::Clover {
            kappa,
            csw,
            boundary,
        } if config.solver.simd > 1 => {
            let params = CloverParams {
                kappa,
                csw,
                boundary: boundary.map(Into::into),
            };
            in_blocks!(CloverSimd, Clover, params)
        }
        FermionConfig::Wilson { kappa, boundary } => {
            let mut op = Wilson::<f64>::new(
                lat,
                WilsonParams {
                    kappa,
                    boundary: boundary.map(Into::into),
                },
            );
            op.set_gauge(u)
                .map_err(|e| CliError::Operator { quark, source: e })?;
            let single = || {
                let mut op = Wilson::<f32>::new(lat, *op.params());
                op.set_gauge(u).map(|()| op)
            };
            solve_quark(lat, &op, single, b, solver, quark)?
        }
        FermionConfig::Clover {
            kappa,
            csw,
            boundary,
        } => {
            let params = CloverParams {
                kappa,
                csw,
                boundary: boundary.map(Into::into),
            };
            let mut op = Clover::<f64>::new(lat, params);
            op.set_gauge(u)
                .map_err(|e| CliError::Operator { quark, source: e })?;
            let single = || {
                let mut op = Clover::<f32>::new(lat, params);
                op.set_gauge(u).map(|()| op)
            };
            solve_quark(lat, &op, single, b, solver, quark)?
        }
    };
    super::check_solution(
        &format!("quark {quark}"),
        solved.0,
        config.solver.tolerance_squared,
    )?;
    Ok(solved)
}

/// Run what the parameter file describes on one process. Relative paths in it are
/// resolved against `base`.
pub fn run(config: &Config, base: &Path) -> Result<Report, CliError> {
    run_on(config, base, Arc::new(SingleComm))
}

/// Run what the parameter file describes on the processes of `comm`; every one of them
/// must make this call and gets the same report.
pub fn run_on(config: &Config, base: &Path, comm: Arc<dyn Comm>) -> Result<Report, CliError> {
    let grid = process_grid(config, comm.size())?;
    let lat = Lattice::new(config.lattice, grid, comm);
    run_logged(config, base, &lat, &mut std::io::sink(), None)
}

/// `run_on` on the lattice `lat`, the links and the solves written to `out` as they are made.
/// `params`: the file, for the blocks between them.
fn run_logged(
    config: &Config,
    base: &Path,
    lat: &Arc<Lattice>,
    out: &mut dyn Write,
    params: Option<&params::Params>,
) -> Result<Report, CliError> {
    let grid = lat.grid;
    let channels = validate(config, grid)?;
    let written = |r: std::io::Result<()>| match r {
        // The reader went away (`ruttice ... | head`): not an error.
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        other => other.map_err(|source| CliError::Io {
            path: PathBuf::from("<stdout>"),
            source,
        }),
    };

    let gauge_path = base.join(&config.gauge.file);
    let format = gauge_file(config.gauge.format)?;
    let mut u = format.read(&gauge_path, lat).map_err(CliError::Gauge)?;
    let plaq = plaquette(&u, &Stencil::nearest(lat, [Boundary::Periodic; NDim]));
    let gauge_fixing_sweeps = match &config.gauge.fixing {
        None => None,
        Some(fixing) => Some(
            fix_coulomb(&mut u, &fixing.coulomb_params())
                .map_err(CliError::GaugeFixing)?
                .iterations,
        ),
    };
    // The links of the operators: gauge smearing after the fixing (it commutes with gauge
    // transformations).
    let (u, plaquette_smeared) = match &config.gauge_smearing {
        None => (u, None),
        Some(g) => {
            let v = g.smearing().apply(&u);
            let p = plaquette(&v, &Stencil::nearest(lat, [Boundary::Periodic; NDim]));
            (v, Some(p))
        }
    };

    let mut log = SolveLog {
        out,
        level: params.map_or(params::VerboseLevel::General, |p| p.main.verbose_level),
        label: String::new(),
    };
    if let Some(p) = params {
        written(write_gauge(
            log.out,
            config,
            [Some(plaq), plaquette_smeared],
            gauge_fixing_sweeps,
        ))?;
        written(p.write_wilson(log.out))?;
        written(log.head())?;
    }
    let mut solves = Vec::new();
    let mut props: Vec<V> = Vec::new();
    for (i, q) in config.quark.iter().enumerate() {
        let quark = i + 1;
        let b = match q.source {
            SourceConfig::Point { position } => point_source::<f64>(lat, position),
            SourceConfig::Exponential {
                position,
                slope,
                power,
            } => exponential_source::<f64>(lat, position, slope, power),
        };
        let counted = crate::meter::Counts::now();
        let start = Instant::now();
        log.label = format!("quark {quark}");
        let solved = solve_one(config, lat, &u, q, &b, quark, &mut log)?;
        let (worst_residual_sqr, s, info) = solved;
        solves.push(SolveReport {
            quark,
            iterations: info.iterations,
            restarts: info.restarts,
            worst_residual_sqr,
            seconds: start.elapsed().as_secs_f64(),
            work: crate::meter::Counts::now().since(&counted),
            peak_memory_gb: memory_usage().map(|(_, peak)| peak),
        });
        written(log.row(solves.last().expect("pushed above")))?;
        props.push(s);
    }

    let mut correlators = Vec::new();
    for i in 0..props.len() {
        for j in i..props.len() {
            for name in &channels {
                let (sink, source) = channel::<Dirac>(name).expect("channel names were checked");
                correlators.push(Correlator {
                    quarks: (i + 1, j + 1),
                    channel: name.clone(),
                    values: meson_correlator(&props[i], &props[j], &sink, &source, &Dirac::GAMMA5),
                });
            }
        }
    }
    let x0 = source_position(&config.quark[0]);
    let label = |name: &str, n: [i64; 3]| format!("{name}[{},{},{}]", n[0], n[1], n[2]);
    for &n in &config.measure.momenta {
        for i in 0..props.len() {
            for j in i..props.len() {
                for name in &channels {
                    let (sink, source) = channel::<Dirac>(name).expect("checked");
                    correlators.push(Correlator {
                        quarks: (i + 1, j + 1),
                        channel: label(name, n),
                        values: meson_correlator_with_momentum(
                            &props[i],
                            &props[j],
                            &sink,
                            &source,
                            &Dirac::GAMMA5,
                            n,
                            x0,
                        ),
                    });
                }
            }
        }
    }
    let (iu, id) = u_and_d(config);
    if config.measure.proton {
        correlators.extend(protons(
            &props[iu],
            &props[id],
            (iu + 1, id + 1),
            &config.measure.momenta,
            x0,
        ));
    }
    let mut sequential_solves = Vec::new();
    if let Some(t) = &config.measure.three_point {
        let (c, solve) = three_point(config, lat, &u, &props, t, x0, &mut log)?;
        correlators.extend(c);
        written(log.row(&solve))?;
        sequential_solves.push(solve);
    }
    Ok(Report {
        grid,
        plaquette: plaq,
        plaquette_smeared,
        gauge_fixing_sweeps,
        solves,
        sequential_solves,
        correlators,
    })
}

/// The proton of u and d at zero momentum and at `momenta`: Γ = 1, γ4 and (1 + γ4)/2.
fn protons(
    u: &V,
    d: &V,
    quarks: (usize, usize),
    momenta: &[[i64; 3]],
    x0: [usize; NDim],
) -> Vec<Correlator> {
    let identity = Dirac::GAMMA[3].mul(&Dirac::GAMMA[3]);
    let mut out = Vec::new();
    // Zero momentum once, whether or not `momenta` lists it.
    let nonzero = momenta.iter().copied().filter(|n| *n != [0; 3]);
    for n in std::iter::once([0; 3]).chain(nonzero) {
        let suffix = if n == [0; 3] {
            String::new()
        } else {
            format!("[{},{},{}]", n[0], n[1], n[2])
        };
        let unity = proton_correlator::<Dirac, f64>(u, d, &identity, n, x0);
        let gamma4 = proton_correlator::<Dirac, f64>(u, d, &Dirac::GAMMA[3], n, x0);
        let upper = unity
            .iter()
            .zip(&gamma4)
            .map(|(a, b)| (*a + *b).scale(0.5))
            .collect();
        for (name, values) in [
            ("proton_unity", unity),
            ("proton_gamma4", gamma4),
            ("proton_upper", upper),
        ] {
            out.push(Correlator {
                quarks,
                channel: format!("{name}{suffix}"),
                values,
            });
        }
    }
    out
}

/// `Measure.three_point`: the sequential source through the sink, solved like the quark it
/// is for, and the two-point function of the sink (`C2_<sink>`) and every current at every
/// momentum (`C3_<current>[n]`, `C3_conserved_V4`), one value for each time slice of the
/// current.
fn three_point(
    config: &Config,
    lat: &Arc<Lattice>,
    u: &Field<f64, Gauge>,
    props: &[V],
    t: &ThreePointConfig,
    x0: [usize; NDim],
    log: &mut SolveLog<'_>,
) -> Result<(Vec<Correlator>, SolveReport), CliError> {
    let (iu, id) = u_and_d(config);
    let t_sink = (x0[3] + t.t_sink) % config.lattice[3];
    // The quark the current is on, and the order of the propagators for the sink.
    let (line, pair, eta, c2) = if t.sink == "proton_upper" {
        let identity = Dirac::GAMMA[3].mul(&Dirac::GAMMA[3]);
        let half = C64::new(0.5, 0.0);
        let sink = ProtonSink::<Dirac> {
            projection: vec![(identity, half), (Dirac::GAMMA[3], half)],
            current: match t.current_on {
                CurrentOn::U => Flavor::U,
                CurrentOn::D => Flavor::D,
            },
            gammas: std::marker::PhantomData,
        };
        let props2 = [&props[iu], &props[id]];
        let line = if t.current_on == CurrentOn::U { iu } else { id };
        let eta = sequential_source::<Dirac, _>(&sink, props2, t_sink, [0; 3], x0);
        (line, (iu, id), eta, sink.two_point(props2, [0; 3], x0))
    } else {
        let (sink_gamma, source_gamma) = channel::<Dirac>(&t.sink).expect("checked");
        let sink = MesonSink::<Dirac> {
            sink: sink_gamma,
            source: source_gamma,
            gammas: std::marker::PhantomData,
        };
        // The current is on the line of the first propagator of the meson.
        let (a, b) = if t.current_on == CurrentOn::U {
            (iu, id)
        } else {
            (id, iu)
        };
        let props2 = [&props[a], &props[b]];
        let eta = sequential_source::<Dirac, _>(&sink, props2, t_sink, [0; 3], x0);
        (a, (a, b), eta, sink.two_point(props2, [0; 3], x0))
    };
    let q = &config.quark[line];
    log.label = format!("seq {}", line + 1);
    let counted = crate::meter::Counts::now();
    let start = Instant::now();
    let (worst_residual_sqr, sigma, info) = solve_one(config, lat, u, q, &eta, line + 1, log)?;
    let solve = SolveReport {
        quark: line + 1,
        iterations: info.iterations,
        restarts: info.restarts,
        worst_residual_sqr,
        seconds: start.elapsed().as_secs_f64(),
        work: crate::meter::Counts::now().since(&counted),
        peak_memory_gb: memory_usage().map(|(_, peak)| peak),
    };
    let quarks = (pair.0 + 1, pair.1 + 1);
    let mut out = vec![Correlator {
        quarks,
        channel: format!("C2_{}", t.sink),
        values: c2,
    }];
    for name in &t.currents {
        if name == "conserved_V4" {
            let (kappa, boundary) = match q.fermion {
                FermionConfig::Wilson { kappa, boundary }
                | FermionConfig::Clover {
                    kappa, boundary, ..
                } => (kappa, boundary[3].into()),
            };
            out.push(Correlator {
                quarks,
                channel: "C3_conserved_V4".into(),
                values: conserved_charge::<Dirac>(&props[line], &sigma, u, kappa, boundary),
            });
            continue;
        }
        let gamma = current_gamma(name).expect("checked");
        for &n in &t.momenta {
            out.push(Correlator {
                quarks,
                channel: format!("C3_{name}[{},{},{}]", n[0], n[1], n[2]),
                values: current_insertion::<Dirac>(&props[line], &sigma, &gamma, n, x0),
            });
        }
    }
    Ok((out, solve))
}

/// A real as Bridge++ writes it: 15 digits.
fn sci(x: f64) -> String {
    super::log::scientific(x, 15)
}

fn three_point_text(t: &ThreePointConfig) -> String {
    format!(
        "sink {} {} time slices after the source, the current on {}; C3 at the time slice of the current (conserved_V4: on the link to the next one)",
        t.sink,
        t.t_sink,
        match t.current_on {
            CurrentOn::U => "u",
            CurrentOn::D => "d",
        }
    )
}

/// Write the report as the file of `Output` has it: comment lines starting with `#` (the measurements of the run, a table of
/// the solves and, for each, its flops), then one line per quark pair, channel and time slice:
/// `<i><j> <channel> <t> <re> <im>`, aligned, in the columns of Bridge++'s reference tables.
pub fn write_report(report: &Report, config: &Config, out: &mut dyn Write) -> std::io::Result<()> {
    if report.grid != [1; NDim] {
        writeln!(out, "# processes  {:?}", report.grid)?;
    }
    writeln!(out, "# plaquette  {:.15}", report.plaquette)?;
    if let (Some(p), Some(g)) = (report.plaquette_smeared, &config.gauge_smearing) {
        writeln!(out, "# plaquette  {p:.15} after gauge smearing {g:?}")?;
    }
    if let Some(sweeps) = report.gauge_fixing_sweeps {
        writeln!(out, "# gauge      Coulomb gauge after {sweeps} sweeps")?;
    }
    let solves: Vec<(String, &SolveReport)> = report
        .solves
        .iter()
        .map(|s| (s.quark.to_string(), s))
        .chain(
            report
                .sequential_solves
                .iter()
                .map(|s| (format!("seq {}", s.quark), s)),
        )
        .collect();
    if !solves.is_empty() {
        writeln!(
            out,
            "# solve  {:>6}  {:>10}  {:>8}  {:>14}  {:>8}  {:>7}",
            "quark", "iterations", "restarts", "|DS-b|^2/|b|^2", "seconds", "peak/GB"
        )?;
        for (quark, s) in &solves {
            writeln!(
                out,
                "# solve  {:>6}  {:>10}  {:>8}  {:>14.3e}  {:>8.3}  {:>7}",
                quark,
                s.iterations,
                s.restarts,
                s.worst_residual_sqr,
                s.seconds,
                s.peak_memory_gb
                    .map_or("-".to_string(), |p| format!("{p:.2}"))
            )?;
        }
        for (quark, s) in &solves {
            writeln!(
                out,
                "# perf   quark {quark}, whole solve: {}",
                s.work.summary(s.seconds)
            )?;
        }
    }
    if let Some(t) = &config.measure.three_point {
        writeln!(out, "# three-point: {}", three_point_text(t))?;
    }
    writeln!(out, "# {}", table_head(report))?;
    table_rows(report, out)
}

/// The width of the column of the channels.
fn channel_width(report: &Report) -> usize {
    let names = report.correlators.iter().map(|c| c.channel.len());
    names.max().unwrap_or(7).max(7)
}

fn table_head(report: &Report) -> String {
    format!(
        "pair  {:<width$}  {:>3}  {:>22}  {:>22}",
        "channel",
        "t",
        "Re C(t)",
        "Im C(t)",
        width = channel_width(report)
    )
}

fn table_rows(report: &Report, out: &mut dyn Write) -> std::io::Result<()> {
    let width = channel_width(report);
    for c in &report.correlators {
        for (t, z) in c.values.iter().enumerate() {
            writeln!(
                out,
                "{}{}      {:<width$}  {:>3}  {:>22}  {:>22}",
                c.quarks.0,
                c.quarks.1,
                c.channel,
                t,
                sci(z.re),
                sci(z.im)
            )?;
        }
    }
    Ok(())
}

/// The block of the links, with the plaquettes before and after the smearing.
fn write_gauge(
    out: &mut dyn Write,
    config: &Config,
    plaquettes: [Option<f64>; 2],
    sweeps: Option<usize>,
) -> std::io::Result<()> {
    block(out, "Gauge")?;
    let g = &config.gauge;
    item(
        out,
        "File",
        format_args!("{} ({})", g.file.display(), g.format.name()),
    )?;
    if let Some(p) = plaquettes[0] {
        item(out, "Plaquette", format_args!("{p:.15}"))?;
    }
    match (&config.gauge_smearing, plaquettes[1]) {
        (Some(g), Some(p)) => {
            item(out, "Smearing", g)?;
            item(out, "Plaq (sm)", format_args!("{p:.15}"))?;
        }
        _ => item(out, "Smearing", "none")?,
    }
    match sweeps {
        Some(n) => item(out, "Fixing", format_args!("Coulomb gauge ({n} sweeps)")),
        None => item(out, "Fixing", "none"),
    }
}

/// What the log says after the solves: the correlators and the performance.
fn write_results(
    report: &Report,
    config: &Config,
    out: &mut dyn Write,
    comm: &dyn Comm,
    start: Instant,
) -> std::io::Result<()> {
    block(out, "Correlators")?;
    if let Some(t) = &config.measure.three_point {
        item(out, "Three-point", three_point_text(t))?;
    }
    writeln!(out, "  {}", table_head(report))?;
    table_rows(report, out)?;
    let total = start.elapsed().as_secs_f64();
    let solves = || report.solves.iter().chain(&report.sequential_solves);
    let seconds = solves().map(|s| s.seconds).sum();
    let mut work = crate::meter::Counts::default();
    for s in solves() {
        work.add(&s.work);
    }
    #[cfg(feature = "cuda-bridge")]
    let device = config.solver.cuda_bridge.then(|| {
        let whole = crate::backend::cuda_bridge::device_info().map(|d| d.memory);
        (crate::backend::cuda_bridge::device_memory().1, whole)
    });
    #[cfg(not(feature = "cuda-bridge"))]
    let device = None;
    Performance {
        timing: vec![
            (
                format!("Solve ({} RHS)", NUM_SOURCES * solves().count()),
                seconds,
            ),
            ("Measure / IO".to_string(), total - seconds),
        ],
        total,
        part: "Solve",
        seconds,
        work: &work,
        sweeps: None,
        device,
    }
    .write(out, comm)
}

/// Run a parameter file for Wilson or clover fermions, with its log on `stdout` (rank 0), and
/// write the output file it names.
pub(super) fn run_params(
    p: &params::Params,
    path: &Path,
    stdout: &mut dyn Write,
    comm: Arc<dyn Comm>,
) -> Result<Outcome, CliError> {
    let start = Instant::now();
    let config = &p.to_config();
    let base = path.parent().unwrap_or(Path::new("."));
    let root = comm.rank() == 0;
    let mut sink = std::io::sink();
    let out: &mut dyn Write = if root { stdout } else { &mut sink };
    let grid = process_grid(config, comm.size())?;
    validate(config, grid)?;
    let io_error = |p: &Path| {
        let p = p.to_path_buf();
        move |e| CliError::Io { path: p, source: e }
    };
    p.write_main(out, path, grid)
        .map_err(io_error(Path::new("<stdout>")))?;
    let lat = Lattice::new(config.lattice, grid, comm);
    let report = run_logged(config, base, &lat, out, Some(p))?;
    match write_results(&report, config, out, lat.comm.as_ref(), start) {
        // The reader went away (`ruttice ... | head`): not an error.
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
        other => other.map_err(io_error(Path::new("<stdout>")))?,
    }
    if let Some(file) = config.output.file.as_ref().filter(|_| root) {
        let target = base.join(file);
        let mut f = std::fs::File::create(&target).map_err(io_error(&target))?;
        write_report(&report, config, &mut f).map_err(io_error(&target))?;
    }
    // A solve that does not converge is an error (`CliError::Solve`): these all did.
    Ok(Outcome {
        solves: report.solves.len() + report.sequential_solves.len(),
        not_converged: 0,
    })
}
