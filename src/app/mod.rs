//! The application layer: read a parameter file, build the pieces it names, run, report.
//! Nothing below this crate knows that parameter files exist.

mod bench;
mod config;
pub mod eigen;
pub mod flow;
pub mod hmc;
mod hmc_log;
pub mod hmc_params;
pub mod keyword;
mod log;
pub mod mdwf;
#[cfg(feature = "cuda-bridge")]
pub(crate) mod mdwf_cuda;
pub mod params;
mod wilson;
#[cfg(feature = "cuda-bridge")]
mod wilson_cuda;

pub use bench::wilson_benchmark;
pub use log::Outcome;
pub use wilson::{run, run_on, write_report, Correlator, Report, SolveReport};

pub use config::{
    BoundaryConfig, ChannelsConfig, Config, CurrentOn, FermionConfig, GaugeConfig,
    GaugeFixingConfig, GaugeFormat, GaugeSmearingConfig, MeasureConfig, MultigridConfig,
    OutputConfig, Precision, QuarkConfig, SolverConfig, SolverKind, SourceConfig, ThreePointConfig,
};

use crate::fermion::{
    solve_even_odd, Bound, Clover, CloverParams, CloverSimd, DiagTerm, EvenOdd, FermionOp,
    GaugeError, OnParity, SplitParity, Su3Recon, Variant, Wilson, WilsonOp, WilsonParams,
    WilsonSimd,
};
use crate::gauge::{fix_coulomb, plaquette, GaugeFixError};
use crate::io::{Binary, BridgeText, GaugeFile, Ildg, IoError, Nersc, Scidac};
use crate::kernel::{Dirac, Gamma, GammaRepre, LaneOf, NColorSpinorReals};
use crate::measure::{
    channel, conserved_charge, current_insertion, exponential_source, meson_correlator,
    meson_correlator_with_momentum, point_source, proton_correlator, sequential_source, Flavor,
    MesonSink, ProtonSink, Sink, CHANNELS, NUM_SOURCES,
};
use crate::solver::preconditioner::multigrid::{Multigrid, MultigridError};
use crate::solver::{
    solve_cgne, BiCgStab, Cg, Convert, Fgmres, SolveError, SolveInfo, Solver, Stop,
};
use crate::{
    Aosoa, Blocks, Boundary, Comm, ConvertFrom, EvenOddIndex, Field, Gauge, Half, Lattice, Layout,
    Lexical, LinearFn, NDim, SingleComm, Spinor, Stencil, Vector, C64,
};
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

type V = Field<f64, Spinor>;

#[derive(Debug)]
pub enum CliError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The parameter file is not valid TOML/YAML or does not have the expected structure.
    Parse(String),
    /// The parameter file is well formed but asks for something impossible.
    Invalid(String),
    /// The lattice cannot be split over the processes the way that was asked for.
    Grid(String),
    Gauge(IoError),
    GaugeFixing(GaugeFixError),
    Operator {
        quark: usize,
        source: GaugeError,
    },
    Solve {
        quark: usize,
        source: SolveError,
    },
    /// The multigrid setup failed.
    Multigrid {
        quark: usize,
        source: MultigridError,
    },
    /// A domain-wall run failed.
    Run(String),
    /// An eigensolver did not reach its tolerance.
    NotConverged(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Io { path, source } => write!(f, "{}: {source}", path.display()),
            CliError::Parse(m) => write!(f, "parameter file: {m}"),
            CliError::Invalid(m) => write!(f, "parameter file: {m}"),
            CliError::Grid(m) => write!(f, "process grid: {m}"),
            CliError::Gauge(e) => write!(f, "gauge configuration: {e}"),
            CliError::GaugeFixing(e) => write!(f, "gauge configuration: {e}"),
            CliError::Operator { quark, source } => write!(f, "quark {quark}: {source}"),
            CliError::Solve { quark, source } => write!(f, "quark {quark}: solver: {source}"),
            CliError::Multigrid { quark, source } => {
                write!(f, "quark {quark}: multigrid setup: {source}")
            }
            CliError::Run(m) | CliError::NotConverged(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for CliError {}

impl CliError {
    /// Whether the run ended because a solve did not reach its tolerance.
    fn is_not_converged(&self) -> bool {
        matches!(
            self,
            CliError::NotConverged(_)
                | CliError::Solve {
                    source: SolveError::NotConverged(_),
                    ..
                }
        )
    }
}

/// Refuses a solution whose residual |D x − b|²/|b|² (`worst` over the right-hand sides) is far
/// above the tolerance of a solve that reported convergence: then the solver was misled (a face exchange
/// exchange or an operator is broken), and the run must not go on as if it had a propagator.
/// A sound solve ends within a few times the tolerance (it stops on the residual of the system
/// it solved, which differs from D's by a preconditioner); below 1e-20, about where double
/// precision stops, nothing is refused.
/// Corrections after the first solve of a propagator run at most: each solves D δ = b − D x for
/// the solution x so far, until |D x − b|²/|b|² is below the tolerance of the parameter file.
pub(crate) const MAX_CORRECTIONS: usize = 5;

/// `Setup.bootstrap_maximum_number_of_rounds`: GCR has stalled when the largest |r|²/|b|² has fallen by less than
/// `STALL_FACTOR` over the last `STALL_WINDOW` steps. At 24⁴ L_s = 16 (8 configurations, the
/// cycle of 3 rounds) |r|²/|b|² falls by 1800 or more in every 10 steps to 1e-18; the cycles
/// known to stall (2, 4, 5, 6 rounds) level off between 1e-6 and 1e-10 and fall by less than 2.
pub(crate) const STALL_WINDOW: usize = 10;
pub(crate) const STALL_FACTOR: f64 = 10.0;

/// The settings `m` as the setup left them, for the rounds the solves add: with the automatic
/// rule (`min_gain`) the rounds it did, `ended` where its probe ended them (`SetupStage::Ended`)
/// or all of them, and no probe in the rounds added (a round added after a stall is done, as in
/// a run with that many rounds).
pub(crate) fn rounds_done(
    m: &crate::solver::preconditioner::multigrid::MdwfMultigridSettings,
    ended: Option<usize>,
) -> crate::solver::preconditioner::multigrid::MdwfMultigridSettings {
    let mut m = *m;
    if m.bootstrap.min_gain.is_some() {
        m.bootstrap.rounds = ended.unwrap_or(m.bootstrap.rounds);
        m.bootstrap.min_gain = None;
    }
    m
}

/// The tolerance of the solver's own system for a correction on the residual r = b − D x, with
/// |r_j|² (`rr`) and |b_j|² (`bb`) of every right-hand side: tolerance |b_j|²/|r_j|² at the
/// smallest, which brings |D x − b|²/|b|² below `tolerance` if the solver's residual and that of
/// D fall alike.
pub(crate) fn correction_tolerance(tolerance: f64, rr: &[f64], bb: &[f64]) -> f64 {
    rr.iter()
        .zip(bb)
        .filter(|(r, _)| **r > 0.0)
        .map(|(r, b)| tolerance * b / r)
        .fold(1.0, f64::min)
}

/// The iterations of the rounds of a solve together.
pub(crate) fn iterations_of(results: &[Result<SolveInfo, SolveError>]) -> usize {
    results
        .iter()
        .map(|r| match r {
            Ok(i) | Err(SolveError::NotConverged(i)) => i.iterations,
            Err(SolveError::Breakdown { iterations, .. }) => *iterations,
            Err(SolveError::MissingPreconditioner) => 0,
        })
        .sum()
}

pub(crate) fn check_solution(what: &str, worst: f64, tolerance_sqr: f64) -> Result<(), CliError> {
    const MARGIN: f64 = 1e3;
    const ROUNDOFF: f64 = 1e-20;
    if worst.is_nan() || (worst > MARGIN * tolerance_sqr && worst > ROUNDOFF) {
        return Err(CliError::Run(format!(
            "{what}: the solver converged to |r|²/|b|² < {tolerance_sqr:e}, but the solution \
             has |Dx−b|²/|b|² = {worst:e}: the operator or the exchanges between processes \
             are not what the solver was given"
        )));
    }
    Ok(())
}

/// The memory of this process in GB: (now, peak so far), from `/proc/self/status`
/// (VmRSS, VmHWM) on Linux; `None` elsewhere.
pub(crate) fn memory_usage() -> Option<(f64, f64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
            .map(|kb| kb / 1048576.0)
    };
    Some((field("VmRSS:")?, field("VmHWM:")?))
}

/// `memory 1.23 GB, peak 2.34 GB`, or nothing where the system does not say.
pub(crate) fn memory_line() -> String {
    memory_usage().map_or(String::new(), |(now, peak)| {
        format!("memory {now:.2} GB, peak {peak:.2} GB")
    })
}

/// The gauge-field format of a name on a command line: text, binary, nersc, ildg or scidac
/// (any case).
pub(crate) fn gauge_format_named(name: &str) -> Option<GaugeFormat> {
    Some(match name.to_ascii_lowercase().as_str() {
        "text" => GaugeFormat::BridgeText,
        "binary" => GaugeFormat::Binary,
        "nersc" => GaugeFormat::Nersc,
        "ildg" => GaugeFormat::Ildg,
        "scidac" => GaugeFormat::Scidac,
        _ => return None,
    })
}

/// The links of the file `path` in the format named `name` (`gauge_format_named`).
pub fn read_gauge_named(
    name: &str,
    path: &std::path::Path,
    lat: &std::sync::Arc<crate::Lattice>,
) -> Result<crate::Field<f64, crate::Gauge>, CliError> {
    let format = gauge_format_named(name)
        .ok_or_else(|| CliError::Invalid(format!("{name}: text, binary, nersc, ildg or scidac")))?;
    gauge_file(format)?.read(path, lat).map_err(CliError::Gauge)
}

/// The links of the file of `gauge` (relative to the directory of the parameter file `file`).
fn read_links(
    lat: &Arc<Lattice>,
    gauge: &params::GaugeBlock,
    file: &Path,
) -> Result<Field<f64, Gauge>, CliError> {
    let path = file
        .parent()
        .map_or(gauge.config_filename_input.clone(), |d| {
            d.join(&gauge.config_filename_input)
        });
    let format = GaugeFormat::from(gauge.gauge_config_type_input);
    gauge_file(format)?
        .read(&path, lat)
        .map_err(CliError::Gauge)
}

/// The block of the links in the log: the file, the plaquette of its links `u`, and the smearing
/// with the plaquette of the links `v` it gives.
fn write_links(
    out: &mut dyn Write,
    lat: &Arc<Lattice>,
    gauge: &params::GaugeBlock,
    u: &Field<f64, Gauge>,
    smeared: Option<(&GaugeSmearingConfig, &Field<f64, Gauge>)>,
) -> std::io::Result<()> {
    let st = Stencil::nearest(lat, [Boundary::Periodic; NDim]);
    // Every process takes part in the sums over the lattice.
    let before = plaquette(u, &st);
    let name = gauge.config_filename_input.display();
    log::block(out, "Gauge")?;
    log::item(
        out,
        "File",
        format_args!("{name} ({})", gauge.gauge_config_type_input),
    )?;
    log::item(out, "Plaquette", format_args!("{before:.15}"))?;
    match smeared {
        None => log::item(out, "Smearing", "none")?,
        Some((config, v)) => {
            let after = plaquette(v, &st);
            log::item(out, "Smearing", config)?;
            log::item(out, "Plaq (sm)", format_args!("{after:.15}"))?;
        }
    }
    log::item(out, "Fixing", "none")
}

/// The links of a parameter file, smeared as `smearing` says, with their block of the log.
pub(crate) fn load_links(
    lat: &Arc<Lattice>,
    gauge: &params::GaugeBlock,
    smearing: Option<&params::GaugeSmearingBlock>,
    file: &Path,
    out: &mut dyn Write,
) -> Result<Field<f64, Gauge>, CliError> {
    let io_error = |e: std::io::Error| CliError::Run(e.to_string());
    let u = read_links(lat, gauge, file)?;
    let Some(g) = smearing.map(|g| g.to_config()) else {
        write_links(out, lat, gauge, &u, None).map_err(io_error)?;
        return Ok(u);
    };
    let v = g.smearing().apply(&u);
    write_links(out, lat, gauge, &u, Some((&g, &v))).map_err(io_error)?;
    Ok(v)
}

/// `load_links` with stout smearing on the device (`GaugeSmearing::levels_on_device`), for the
/// `cuda_bridge` backend. On 24³×48 it saves nothing yet: the CPU smeared in about 2 s,
/// and the device's first CUDA call (its context) now comes here; it scales with the volume and
/// the steps, where the CPU does not keep up. The links agree with those smeared on the CPU to
/// 1e-13 a step (`tests/cuda_bridge.rs`), not bit for bit. APE smearing stays on the CPU.
#[cfg(feature = "cuda-bridge")]
pub(crate) fn load_links_on_device(
    lat: &Arc<Lattice>,
    gauge: &params::GaugeBlock,
    smearing: Option<&params::GaugeSmearingBlock>,
    file: &Path,
    out: &mut dyn Write,
) -> Result<Field<f64, Gauge>, Box<dyn std::error::Error>> {
    let g = match smearing.map(|g| g.to_config()) {
        Some(g @ GaugeSmearingConfig::Stout { .. }) => g,
        _ => return Ok(load_links(lat, gauge, smearing, file, out)?),
    };
    let u = read_links(lat, gauge, file)?;
    let device_u = crate::backend::cuda_bridge::DeviceLinks::from_host(&u)?;
    let v = match g.smearing().levels_on_device(&device_u)?.pop() {
        Some(last) => last.to_host()?,
        None => return Ok(load_links(lat, gauge, None, file, out)?),
    };
    write_links(out, lat, gauge, &u, Some((&g, &v)))?;
    Ok(v)
}

/// The reader and writer of the gauge-field format `f`.
pub(crate) fn gauge_file(f: GaugeFormat) -> Result<Box<dyn GaugeFile>, CliError> {
    Ok(match f {
        GaugeFormat::BridgeText => Box::new(BridgeText),
        GaugeFormat::Binary => Box::new(Binary),
        GaugeFormat::Nersc => Box::new(Nersc),
        GaugeFormat::Ildg => Box::new(Ildg::default()),
        GaugeFormat::Scidac => Box::new(Scidac::default()),
        #[cfg(feature = "hdf5")]
        GaugeFormat::Hdf5 => Box::new(crate::io::Hdf5::default()),
        #[cfg(not(feature = "hdf5"))]
        GaugeFormat::Hdf5 => {
            return invalid("format hdf5 needs a program built with the feature hdf5".into())
        }
    })
}

fn invalid<T>(message: String) -> Result<T, CliError> {
    Err(CliError::Invalid(message))
}

/// Split the lattice over `processes` processes: each prime factor goes to the direction
/// whose local extent is largest among those it divides (the later direction on a tie).
fn choose_grid(lattice: [usize; NDim], processes: usize) -> Option<[usize; NDim]> {
    let (mut grid, mut local, mut left) = ([1; NDim], lattice, processes);
    let mut factors = Vec::new();
    let mut p = 2;
    while left > 1 {
        if left.is_multiple_of(p) {
            factors.push(p);
            left /= p;
        } else {
            p += 1;
        }
    }
    for p in factors.into_iter().rev() {
        let mu = (0..NDim)
            .filter(|mu| local[*mu].is_multiple_of(p))
            .max_by_key(|mu| local[*mu])?;
        grid[mu] *= p;
        local[mu] /= p;
    }
    Some(grid)
}

/// The process grid for `lattice` on `processes` processes: `requested` if it fits,
/// otherwise one chosen here.
pub(crate) fn grid_for(
    lattice: [usize; NDim],
    requested: Option<[usize; NDim]>,
    processes: usize,
) -> Result<[usize; NDim], CliError> {
    if lattice.contains(&0) {
        return invalid(format!("lattice extents must be positive, got {lattice:?}"));
    }
    match requested {
        Some(grid) => {
            let fits = (0..NDim).all(|mu| grid[mu] > 0 && lattice[mu].is_multiple_of(grid[mu]));
            let needed: usize = grid.iter().product();
            if needed != processes {
                // One process where several were asked for usually means the launcher
                // belongs to another MPI installation than the one the program was
                // built with: every process then believes it is alone.
                let hint = if processes == 1 {
                    "; if the program was started with mpirun, check that mpirun comes \
                     from the MPI installation the program was built with"
                } else {
                    ""
                };
                Err(CliError::Grid(format!(
                    "the process grid {grid:?} needs {needed} processes, but there are \
                     {processes}{hint}"
                )))
            } else if !fits {
                Err(CliError::Grid(format!(
                    "{grid:?} does not divide the lattice {lattice:?}"
                )))
            } else {
                Ok(grid)
            }
        }
        None => choose_grid(lattice, processes).ok_or_else(|| {
            CliError::Grid(format!(
                "the lattice {lattice:?} cannot be split evenly over {processes} processes"
            ))
        }),
    }
}

/// Load, run on one process, print to `stdout`, and write the output file if the
/// parameter file names one.
pub fn run_file(path: &Path, stdout: &mut dyn Write) -> Result<Outcome, CliError> {
    run_file_on(path, stdout, Arc::new(SingleComm), false)
}

/// `run_file` on the processes of `comm`, with the first lines of a log (`log::banner`) for
/// `banner`. Only rank 0 prints and writes.
pub(crate) fn run_file_on(
    path: &Path,
    stdout: &mut dyn Write,
    comm: Arc<dyn Comm>,
    banner: bool,
) -> Result<Outcome, CliError> {
    crate::env::refuse_removed().map_err(CliError::Invalid)?;
    let root = comm.rank() == 0;
    let io_error = |e| CliError::Io {
        path: PathBuf::from("<stdout>"),
        source: e,
    };
    if hmc::is_hmc_file(path)? {
        let config = hmc::HmcConfig::load(path)?;
        set_threads(config.cpu_thread)?;
        crate::meter::set_flop_scheme(config.flop_scheme);
        set_su3_recon(config.su3_recon, config.device, "HMC.su3_recon")?;
        if banner {
            let backend = match config.device {
                true => params::Backend::CudaBridge,
                false => params::Backend::Cpu,
            };
            log::banner(stdout, comm.as_ref(), backend).map_err(io_error)?;
        }
        let base = path.parent().unwrap_or(Path::new("."));
        let mut sink = std::io::sink();
        let out: &mut dyn Write = if root { stdout } else { &mut sink };
        return hmc::run_on(&config, base, out, comm).map(|report| Outcome {
            solves: report.solves,
            not_converged: 0,
        });
    }
    if params::EigenParams::is_eigen_file(path)? {
        let p = params::EigenParams::load(path)?;
        set_threads(p.main.cpu_thread)?;
        crate::meter::set_flop_scheme(p.main.flop_scheme);
        let device = p.main.backend == params::Backend::CudaBridge;
        set_su3_recon(p.gauge.su3_recon, device, "Gauge.su3_recon")?;
        if banner {
            log::banner(stdout, comm.as_ref(), p.main.backend).map_err(io_error)?;
        }
        let mut sink = std::io::sink();
        let out: &mut dyn Write = if root { stdout } else { &mut sink };
        return eigen::run_on(&p, path, out, comm).map(|()| Outcome::default());
    }
    if !params::is_bridge_style(path)? {
        return invalid(format!(
            "{}: no Main section. A parameter file has the sections of Bridge++ (Main, Gauge, \
             Fopr, Solver, Source, …; see examples/), or is an HMC file (hmc, actions)",
            path.display()
        ));
    }
    let p = params::Params::load(path)?;
    if let Some(file) = &p.multigrid_file {
        same_input(
            &path.parent().map_or(file.clone(), |d| d.join(file)),
            comm.as_ref(),
        )?;
    }
    set_threads(p.main.cpu_thread)?;
    crate::meter::set_flop_scheme(p.main.flop_scheme);
    let device = p.main.backend == params::Backend::CudaBridge;
    set_su3_recon(p.gauge.su3_recon, device, "Gauge.su3_recon")?;
    if banner {
        log::banner(stdout, comm.as_ref(), p.main.backend).map_err(io_error)?;
    }
    if p.fopr.fermion_type.is_domain_wall() {
        // Only rank 0 prints.
        let mut sink = std::io::sink();
        let out: &mut dyn Write = if root { stdout } else { &mut sink };
        return mdwf::run_on(&p, path, (91, 91), out, comm)
            .map_err(|e| CliError::Run(e.to_string()));
    }
    wilson::run_params(&p, path, stdout, comm)
}

/// `ruttice --check`: everything about a parameter file that can be said without the links and
/// without a device, for the number of processes the file asks for. Returned: what the file is.
fn check_file(path: &Path) -> Result<String, CliError> {
    crate::env::refuse_removed().map_err(CliError::Invalid)?;
    let base = path.parent().unwrap_or(Path::new("."));
    let grid_of =
        |lattice, grid: [usize; NDim]| grid_for(lattice, Some(grid), grid.iter().product());
    let (what, lattice, grid, backend, threads, input);
    if hmc::is_hmc_file(path)? {
        let config = hmc::HmcConfig::load(path)?;
        check_su3_recon(config.su3_recon, config.device, "HMC.su3_recon")?;
        lattice = config.lattice;
        grid = grid_of(lattice, config.process_grid.unwrap_or([1; NDim]))?;
        let local = std::array::from_fn(|mu| lattice[mu] / grid[mu]);
        config.check_blocks(local)?;
        if config.device && grid != [1; NDim] {
            if let Some(why) = hmc::refused_on_several(&config.actions, local) {
                return invalid(format!(
                    "Main.backend cuda_bridge on several processes: {why}"
                ));
            }
        }
        what = match config.hmc.trajectories {
            1 => "HMC, 1 trajectory".to_string(),
            n => format!("HMC, {n} trajectories"),
        };
        backend = match config.device {
            true => params::Backend::CudaBridge,
            false => params::Backend::Cpu,
        };
        threads = config.cpu_thread;
        input = match &config.start {
            hmc::StartConfig::File { file, .. } => Some(base.join(file)),
            _ => None,
        };
    } else if params::EigenParams::is_eigen_file(path)? {
        let p = params::EigenParams::load(path)?;
        let device = p.main.backend == params::Backend::CudaBridge;
        check_su3_recon(p.gauge.su3_recon, device, "Gauge.su3_recon")?;
        lattice = p.main.lattice_size;
        grid = grid_of(lattice, p.main.grid_size)?;
        what = format!("eigenvalues, {}", p.fopr.fermion_type);
        (backend, threads) = (p.main.backend, p.main.cpu_thread);
        input = Some(base.join(&p.gauge.config_filename_input));
    } else {
        let p = params::Params::load(path)?;
        let device = p.main.backend == params::Backend::CudaBridge;
        check_su3_recon(p.gauge.su3_recon, device, "Gauge.su3_recon")?;
        lattice = p.main.lattice_size;
        grid = grid_of(lattice, p.main.grid_size)?;
        if !p.fopr.fermion_type.is_domain_wall() {
            wilson::validate(&p.to_config(), grid)?;
        }
        what = format!("propagators, {}", p.fopr.fermion_type);
        (backend, threads) = (p.main.backend, p.main.cpu_thread);
        input = Some(base.join(&p.gauge.config_filename_input));
    }
    if threads == Some(0) {
        return invalid("cpu_thread: at least 1".to_string());
    }
    let ranks: usize = grid.iter().product();
    let s = if ranks == 1 { "" } else { "es" };
    let mut text = format!(
        "{}: OK ({what} | lattice {lattice:?} | {ranks} process{s} {grid:?} | {backend})",
        path.display()
    );
    if let Some(input) = input.filter(|f| !f.exists()) {
        text += &format!(
            "\n[WARN] the gauge configuration {} is not there",
            input.display()
        );
    }
    Ok(text)
}

/// Refuses `su3_recon : 12` on the CPU, whose operators keep whole links. `key` is the name of the
/// key in the file.
fn check_su3_recon(recon: Su3Recon, device: bool, key: &str) -> Result<(), CliError> {
    if !device && recon == Su3Recon::Twelve {
        return invalid(format!(
            "{key} 12: the operators of the CPU keep whole links; write auto or 18, or take \
             Main.backend cuda_bridge"
        ));
    }
    Ok(())
}

/// Tells the operators of this run how to keep the links.
fn set_su3_recon(recon: Su3Recon, device: bool, key: &str) -> Result<(), CliError> {
    check_su3_recon(recon, device, key)?;
    #[cfg(feature = "cuda-bridge")]
    crate::backend::cuda_bridge::set_su3_recon(recon);
    Ok(())
}

/// Make the thread pool of this process with `threads` threads (`cpu_thread` of a
/// parameter file), pinning its threads when `RUTTICE_PIN=1`. The pool is made once: asking
/// for another size later is an error.
fn set_threads(threads: Option<usize>) -> Result<(), CliError> {
    let Some(n) = threads else {
        return Ok(());
    };
    if n == 0 {
        return invalid("cpu_thread: at least 1".to_string());
    }
    let made = crate::lattice::pool::init_global_pool(Some(n));
    match (made, rayon::current_num_threads()) {
        (Err(_), have) if have != n => invalid(format!(
            "cpu_thread {n}: the thread pool already has {have} threads"
        )),
        _ => Ok(()),
    }
}

const USAGE: &str = "\
usage: ruttice PARAMETER_FILE
       ruttice --check PARAMETER_FILE   check the file only: no solve, no GPU
       ruttice --version                the version and how the program was compiled

Reads a parameter file (.yaml, .yml or .toml) in the style of Bridge++ and solves for the
quark propagators it describes (Wilson, clover or domain-wall fermions), printing meson
two-point functions; with an Eigensolver section, the eigenvalues of the fermion operator; or
an HMC file, and generates gauge configurations. See examples/.";

/// How long a process whose run failed waits for the others to end too, before it stops them.
const WAIT_FOR_THE_OTHERS: std::time::Duration = std::time::Duration::from_secs(10);

/// An error on every process unless all of them have the same parameter file and the same
/// `RUTTICE_*` variables. With different ones they would compute different things together, or
/// wait for each other for ever.
fn same_on_every_process(file: &Path, comm: &dyn Comm) -> Result<(), CliError> {
    if comm.size() == 1 {
        return Ok(());
    }
    same_input(file, comm)?;
    // A checksum of 48 bits, which a real holds exactly.
    let variables = crate::numerics::fnv1a(crate::env::of_the_run().as_bytes()) >> 16;
    let mut of_rank = vec![0.0; comm.size()];
    of_rank[comm.rank()] = variables as f64;
    comm.sum(&mut of_rank);
    match of_rank.iter().position(|v| *v != of_rank[0]) {
        Some(rank) => invalid(format!(
            "the RUTTICE_* variables of process {rank} differ from those of process 0; the \
             launcher must pass them on (mpirun -x NAME of Open MPI)"
        )),
        None => Ok(()),
    }
}

/// An input file `path` next to the parameter file, the same on every process of `comm`.
fn same_input(path: &Path, comm: &dyn Comm) -> Result<(), CliError> {
    crate::io::same_on_every_process(path, comm).map_err(|e| CliError::Invalid(e.to_string()))
}

/// The whole program: interpret the command line (without the program name), run, and
/// return the exit code: 0; 1 for a run that failed; 2 where a solve did not reach its tolerance,
/// after the rest of the run. Every process of `comm` makes this call, with one result; only
/// rank 0 prints.
pub fn command_line(args: &[String], comm: Arc<dyn Comm>, stdout: &mut dyn Write) -> u8 {
    let root = comm.rank() == 0;
    let file = match args {
        [flag] if flag == "-h" || flag == "--help" => {
            if root {
                // Nothing useful can be done if printing the help fails.
                let _ = writeln!(stdout, "{USAGE}");
            }
            return 0;
        }
        [flag] if flag == "-V" || flag == "--version" => {
            if root {
                let _ = log::version(stdout);
            }
            return 0;
        }
        [flag, file] if flag == "--check" => {
            let checked = check_file(Path::new(file));
            if root {
                match &checked {
                    Ok(text) => {
                        let _ = writeln!(stdout, "{text}");
                    }
                    Err(e) => eprintln!("ruttice: {e}"),
                }
            }
            return u8::from(checked.is_err());
        }
        [file] if !file.starts_with('-') => file,
        _ => {
            if root {
                eprintln!("{USAGE}");
            }
            return 1;
        }
    };
    quiet_out_of_device_memory();
    let start = std::time::Instant::now();
    let several = comm.size() > 1;
    let rank = comm.rank();
    crate::notice::open(root);
    if let (false, Some(n)) = (several, crate::env::launched_processes()) {
        crate::notice::warn(format!(
            "the launcher started {n} processes, but each of them runs alone and writes the same \
             files: start ruttice-mpi with the launcher of the MPI library it was built with"
        ));
    }
    let stdout = &mut log::Log::new(stdout);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        same_on_every_process(Path::new(file), comm.as_ref())?;
        run_file_on(Path::new(file), stdout, comm.clone(), true)
    }));
    // The first process that failed, where every process came to the end.
    let mut failed_first = None;
    if let (true, Ok(outcome)) = (several, &result) {
        // An error met by this process alone leaves the others waiting for it.
        if !comm.all_done(outcome.as_ref().err().map(|_| WAIT_FOR_THE_OTHERS)) {
            if let Err(e) = outcome {
                eprintln!("ruttice: process {rank}: {e}");
            }
            // `mpi::run` takes the other processes down.
            std::panic::resume_unwind(Box::new("the other processes were still running"));
        }
        let mut failed = vec![0.0; comm.size()];
        failed[rank] = f64::from(u8::from(outcome.is_err()));
        comm.sum(&mut failed);
        failed_first = failed.iter().position(|f| *f > 0.0);
    }
    let message = match &result {
        Ok(Ok(outcome)) => match failed_first {
            Some(process) => Err(format!("process {process} failed")),
            None => Ok(outcome),
        },
        Ok(Err(e)) => Err(e.to_string()),
        Err(payload) => Err(match out_of_device_memory(&**payload) {
            Some(message) => message.to_string(),
            None => format!("internal error: {}", panic_message(&**payload)),
        }),
    };
    // The panic hook has printed the other panics.
    let refused = |p| out_of_device_memory(p).is_some();
    match (&message, &result) {
        (Err(message), Err(payload)) if refused(&**payload) => match several {
            true => eprintln!("ruttice: process {rank}: {message}"),
            false => eprintln!("ruttice: {message}"),
        },
        (Err(message), Ok(_)) if root => eprintln!("ruttice: {message}"),
        (Err(message), Ok(_)) if Some(rank) == failed_first => {
            eprintln!("ruttice: process {rank}: {message}")
        }
        _ => {}
    }
    if root {
        let _ = log::last_lines(
            stdout,
            message.as_ref().copied().map_err(String::as_str),
            start,
        );
        let _ = stdout.flush();
    }
    crate::notice::close();
    let result = match result {
        Ok(result) => result,
        Err(payload) if refused(&*payload) && !several => return 1,
        // The other processes may be waiting for this one: `mpi::run` takes them down.
        Err(payload) => std::panic::resume_unwind(payload),
    };
    match result {
        // The run failed, though not on this process.
        Ok(_) if failed_first.is_some() => 1,
        Ok(outcome) if outcome.not_converged == 0 => 0,
        Ok(_) => 2,
        Err(e) if e.is_not_converged() => 2,
        Err(_) => 1,
    }
}

/// The start of the message of the panic of a device that refused memory
/// (`backend::cuda_bridge::CudaError`): `command_line` reports it as an error.
pub(crate) const OUT_OF_DEVICE_MEMORY: &str = "out of device memory";

/// The text of a panic.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    let text = payload.downcast_ref::<String>().map(String::as_str);
    text.or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("a panic without a message")
}

/// The message of a panic for memory the device refused, if it is one.
fn out_of_device_memory(payload: &(dyn std::any::Any + Send)) -> Option<&str> {
    let message = panic_message(payload);
    message.starts_with(OUT_OF_DEVICE_MEMORY).then_some(message)
}

/// The message of a panic for a solve of HMC that failed, if it is one.
fn hmc_solve_failed(payload: &(dyn std::any::Any + Send)) -> Option<&str> {
    let message = payload.downcast_ref::<String>()?;
    message
        .starts_with(crate::hmc::SOLVE_FAILED)
        .then_some(message)
}

/// The panic hook leaves out the panics for memory the device refused and for a solve of HMC that
/// failed (`command_line` prints them as errors) and prints every other panic as before.
fn quiet_out_of_device_memory() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let known = |p| out_of_device_memory(p).or(hmc_solve_failed(p));
            if known(info.payload()).is_none() {
                previous(info);
            }
        }));
    });
}
