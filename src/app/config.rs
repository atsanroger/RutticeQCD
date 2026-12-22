//! What a Wilson or clover run is made of, as the program holds it (`Config`): the lattice,
//! the gauge configuration and what is done to it, the solver, the quarks, what is measured
//! and where it goes. The parameter file is read by `params` (`Params::to_config`); the
//! pieces here that say `Deserialize` are the ones a file holds in the same shape (gauge
//! smearing, boundary conditions and formats in the HMC file; the channels; the output).

use crate::gauge::CoulombParams;
use crate::solver::preconditioner::multigrid::{
    CoarseSolverChoice, MultigridParams, SmootherChoice,
};
use crate::solver::Stop;
use crate::{Boundary, NDim};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Lattice extents [Lx, Ly, Lz, Lt].
    pub lattice: [usize; NDim],
    /// Number of processes in each direction when the program runs on several. Their
    /// product must be the number of processes. Chosen automatically when absent.
    pub process_grid: Option<[usize; NDim]>,
    pub gauge: GaugeConfig,
    /// Gauge smearing: the fermion operators are made of smeared links (stout or APE).
    /// Not to be confused with the smearing of quark sources (operator smearing), which is
    /// `quark.source`; a key called just `smearing` or `smear` is refused for that reason.
    pub gauge_smearing: Option<GaugeSmearingConfig>,
    pub solver: SolverConfig,
    /// One entry per quark flavor. Correlators are computed for every pair (i, j), i <= j.
    pub quark: Vec<QuarkConfig>,
    pub measure: MeasureConfig,
    pub output: OutputConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GaugeConfig {
    /// Path of the configuration; relative paths are taken from the parameter file's directory.
    pub file: PathBuf,
    pub format: GaugeFormat,
    /// Fix the gauge of the configuration before anything else; no fixing when absent.
    pub fixing: Option<GaugeFixingConfig>,
}

/// Gauge smearing, applied `steps` times to the links (after gauge fixing) before the
/// fermion operators are made of them. ρ is the weight of the staples of every plane, or of
/// the spatial planes only (`spatial_only`: the time links are kept).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum GaugeSmearingConfig {
    /// V = exp(iQ) U, iQ the traceless anti-Hermitian part of ρ (staples) U†.
    Stout {
        rho: f64,
        steps: usize,
        #[serde(default)]
        spatial_only: bool,
    },
    /// V = the SU(3) matrix closest to (1 − ρ) U + ρ (staples), found by SU(2) subgroups.
    Ape {
        rho: f64,
        steps: usize,
        #[serde(default)]
        spatial_only: bool,
        /// The projection to SU(3) stops when a sweep over the subgroups changes the links
        /// by less than this (1 − ⟨Re tr ΔG⟩/3) ...
        #[serde(default = "ape_tolerance")]
        tolerance: f64,
        /// ... and fails after this many sweeps.
        #[serde(default = "ape_max_iterations")]
        max_iterations: usize,
    },
}

fn ape_tolerance() -> f64 {
    1.0e-15
}
fn ape_max_iterations() -> usize {
    100
}

impl GaugeSmearingConfig {
    pub fn smearing(&self) -> crate::gauge::GaugeSmearing {
        use crate::gauge::smearing::{spatial, uniform, Ape, Smear, Stout};
        let weights = |rho: f64, spatial_only: bool| {
            if spatial_only {
                spatial(rho)
            } else {
                uniform(rho)
            }
        };
        match *self {
            GaugeSmearingConfig::Stout {
                rho,
                steps,
                spatial_only,
            } => crate::gauge::GaugeSmearing {
                smear: Smear::Stout(Stout {
                    rho: weights(rho, spatial_only),
                }),
                steps,
            },
            GaugeSmearingConfig::Ape {
                rho,
                steps,
                spatial_only,
                tolerance,
                max_iterations,
            } => crate::gauge::GaugeSmearing {
                smear: Smear::Ape(Ape {
                    rho: weights(rho, spatial_only),
                    tolerance,
                    max_iterations,
                }),
                steps,
            },
        }
    }
}

/// Gauge fixing. The defaults are those of the Bridge++ test `Spectrum_Clover_Hadron2ptFunction`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GaugeFixingConfig {
    Coulomb {
        /// Stop when the violation is below this on every time slice.
        tolerance_squared: f64,
        max_iterations: usize,
        /// Sweeps without overrelaxation at the start and after every reset.
        naive_iterations: usize,
        /// Measure the violation every this many sweeps.
        measure_interval: usize,
        /// Apply a random gauge transformation to time slices not converged after this
        /// many sweeps.
        reset_interval: usize,
        overrelaxation: f64,
        /// Seed for the random gauge transformations of a reset.
        seed: u64,
    },
}

impl GaugeFixingConfig {
    pub(crate) fn coulomb_params(&self) -> CoulombParams {
        match *self {
            GaugeFixingConfig::Coulomb {
                tolerance_squared,
                max_iterations,
                naive_iterations,
                measure_interval,
                reset_interval,
                overrelaxation,
                seed,
            } => CoulombParams {
                max_iterations,
                naive_iterations,
                measure_interval,
                reset_interval,
                tolerance_sqr: tolerance_squared,
                overrelaxation,
                seed,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GaugeFormat {
    /// Plain text, one real per line (the Bridge++ text format).
    #[default]
    BridgeText,
    /// Big-endian doubles without a header (the Bridge++ binary format).
    #[serde(alias = "bridge_binary")]
    Binary,
    /// The NERSC format: a text header, then the links.
    Nersc,
    /// The ILDG format: binary data in a LIME container.
    Ildg,
    /// A lattice-color-matrix record written by the SciDAC QIO library, in a LIME
    /// container.
    Scidac,
    /// The dataset `gauge` of an HDF5 file; needs a program built with the feature `hdf5`.
    Hdf5,
}

impl GaugeFormat {
    /// As `gauge_config_type_input` names it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::BridgeText => "Text",
            Self::Binary => "Binary",
            Self::Nersc => "NERSC",
            Self::Ildg => "ILDG",
            Self::Scidac => "SciDAC",
            Self::Hdf5 => "HDF5",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QuarkConfig {
    pub fermion: FermionConfig,
    pub source: SourceConfig,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FermionConfig {
    Wilson {
        kappa: f64,
        boundary: [BoundaryConfig; NDim],
    },
    Clover {
        kappa: f64,
        csw: f64,
        boundary: [BoundaryConfig; NDim],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryConfig {
    Periodic,
    Antiperiodic,
    Dirichlet,
}

impl From<BoundaryConfig> for Boundary {
    fn from(b: BoundaryConfig) -> Self {
        match b {
            BoundaryConfig::Periodic => Boundary::Periodic,
            BoundaryConfig::Antiperiodic => Boundary::Antiperiodic,
            BoundaryConfig::Dirichlet => Boundary::Dirichlet,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SourceConfig {
    /// Unit sources at one site.
    Point { position: [usize; NDim] },
    /// Smeared sources (source smearing, not gauge smearing) on the time slice of
    /// `position`: the wave function exp(-slope * r^power), normalized.
    /// Gauge dependent; see `gauge.fixing`.
    Exponential {
        position: [usize; NDim],
        slope: f64,
        power: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverConfig {
    pub kind: SolverKind,
    /// Solve through the Schur complement on the even sites. With the multigrid its coarse
    /// system is then solved on the even coarse sites too (where the coarse lattice has
    /// even extents); `false` is the whole lattice on both.
    pub even_odd: bool,
    /// Stop when |r|^2 / |b|^2 is below this for every right-hand side.
    pub(crate) tolerance_squared: f64,
    /// Iterations before the true residual is recomputed and the solver restarts.
    pub max_iterations: usize,
    pub max_restarts: usize,
    /// Lattice sites computed together, as the lanes of one SIMD register: 1 (the usual
    /// layout of the fields), 2, 4 or 8. In double precision 4 fills a 256-bit register
    /// and 8 a 512-bit one.
    pub simd: usize,
    /// Solve on the GPU, with the kernels of `backend::cuda_bridge`.
    pub cuda_bridge: bool,
    /// Precondition with two-level multigrid.
    pub multigrid: Option<MultigridConfig>,
}

/// The multigrid preconditioner. Everything except `block` defaults to the parameters of
/// the Bridge++ test `test_alt_Multigrid.yaml`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultigridConfig {
    /// Block size [bx, by, bz, bt]: the aggregates of the coarse lattice and the blocks of
    /// the smoother. Must divide the lattice.
    pub block: [usize; NDim],
    pub test_vectors: usize,
    pub setup_iterations: usize,
    /// The coarse solver.
    pub coarse_solver: CoarseSolverKind,
    /// The coarse solve stops at this |r|^2 / |b|^2 ...
    pub(crate) coarse_tolerance_squared: f64,
    /// ... or after this many iterations (for GMRES: the m of GMRES(m), no restarts).
    pub coarse_max_iterations: usize,
    /// Precondition the coarse operator by the inverse of its diagonal blocks.
    pub precondition_coarse_diagonal: bool,
    /// The smoother.
    pub smoother: SmootherKind,
    /// Smooth before the coarse correction too, instead of starting from x = b.
    pub pre_smoothing: bool,
    /// SAP: cycles ...
    pub(crate) smoother_cycles: usize,
    /// ... and minimal-residual steps per block in each cycle.
    pub(crate) smoother_block_steps: usize,
    /// GMRES: the m of GMRES(m) ...
    pub(crate) smoother_iterations: usize,
    /// ... and an earlier stop at this |r|^2 / |b|^2.
    pub(crate) smoother_tolerance_squared: f64,
    /// Precision the preconditioner works in; the outer solve is always double.
    pub precision: Precision,
    /// Seed of the random initial test vectors.
    pub seed: u64,
    /// Levels below the coarse lattice for the coarse solves: the super-block sizes of
    /// the second and the third level (coarse sites per direction).
    pub(crate) level2_super_block: Option<usize>,
    pub(crate) level3_super_block: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmootherKind {
    /// Schwarz alternating procedure (the Bridge++ clover multigrid).
    #[default]
    Sap,
    /// GMRES(m) on the operator (the CUDA domain-wall multigrid).
    Gmres,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoarseSolverKind {
    #[default]
    Bicgstab,
    Gmres,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    #[default]
    Single,
    Double,
}

impl MultigridConfig {
    /// What the Wilson and clover multigrid on the device does not do yet, if this asks for
    /// it: the levels below the coarse lattice, the coarse operator preconditioned by its
    /// blocks.
    pub(crate) fn refused_on_the_device(&self) -> Option<String> {
        if self.level2_super_block.is_some() {
            return Some(
                "MultiGrid.MultiGrid_Level2: the levels below the coarse lattice of the Wilson and clover multigrid are not on the device yet".into(),
            );
        }
        self.precondition_coarse_diagonal.then(|| {
            "MultiGrid.MultiGrid_Level1.precondition_diagonal: the coarse operator preconditioned by its blocks is not on the device for Wilson and clover fermions; leave it false".into()
        })
    }

    /// `even_odd`: that of the solver (`SolverConfig::even_odd`), which the coarse solves
    /// follow.
    pub fn params(&self, even_odd: bool) -> MultigridParams {
        MultigridParams {
            block: self.block,
            num_test_vectors: self.test_vectors,
            setup_iterations: self.setup_iterations,
            coarse_stop: Stop::simple(self.coarse_tolerance_squared, self.coarse_max_iterations),
            coarse_solver: match self.coarse_solver {
                CoarseSolverKind::Bicgstab => CoarseSolverChoice::BiCgStab,
                CoarseSolverKind::Gmres => CoarseSolverChoice::Gmres,
            },
            smoother: match self.smoother {
                SmootherKind::Sap => SmootherChoice::Sap {
                    cycles: self.smoother_cycles,
                    block_steps: self.smoother_block_steps,
                },
                SmootherKind::Gmres => SmootherChoice::Gmres {
                    iterations: self.smoother_iterations,
                    tolerance_sqr: self.smoother_tolerance_squared,
                },
            },
            pre_smoothing: self.pre_smoothing,
            precondition_coarse_diagonal: self.precondition_coarse_diagonal,
            coarse_even_odd: even_odd,
            seed: self.seed,
            levels: [
                self.level2_super_block.unwrap_or(0),
                self.level2_super_block
                    .and(self.level3_super_block)
                    .unwrap_or(0),
                0,
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    /// Conjugate gradient on the normal equations.
    CgNormal,
    /// BiCGStab on the operator itself.
    Bicgstab,
    /// Flexible GMRES on the operator itself; `max_iterations` is the size of the Krylov
    /// space built before a restart. The solver to use with `multigrid`.
    Fgmres,
}

#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasureConfig {
    /// Meson channels to compute: `"all"` or a list of names. All of them when absent.
    #[serde(default)]
    pub channels: ChannelsConfig,
    /// The channels (and the proton) also at these momenta p = 2π n / L, n given as three
    /// integers; the sink weighted by e^{+i p·(x − x0)} as in Bridge++.
    #[serde(default)]
    pub momenta: Vec<[i64; 3]>,
    /// The proton correlator, u = quark 1 and d = quark 2 (quark 1 when there is one).
    #[serde(default)]
    pub proton: bool,
    /// A connected three-point function by a sequential source through the sink.
    pub three_point: Option<ThreePointConfig>,
}

/// A three-point function: the sink `sink` (a meson channel, or `proton_upper`, the proton
/// projected by (1 + γ4)/2) at zero momentum, `t_sink` time slices after the source, the
/// currents `currents` inserted on the line of quark `current_on` at the momenta `momenta`.
/// u is quark 1 and d quark 2 (quark 1 when there is one).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThreePointConfig {
    pub t_sink: usize,
    pub sink: String,
    pub current_on: CurrentOn,
    pub currents: Vec<String>,
    #[serde(default = "zero_momentum")]
    pub momenta: Vec<[i64; 3]>,
}

fn zero_momentum() -> Vec<[i64; 3]> {
    vec![[0; 3]]
}

/// The quark whose line the current is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum CurrentOn {
    #[serde(alias = "U")]
    #[serde(rename = "u")]
    U,
    #[serde(alias = "D")]
    #[serde(rename = "d")]
    D,
}

/// Which meson channels to compute.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(try_from = "ChannelsText")]
pub enum ChannelsConfig {
    /// Every channel the program knows.
    #[default]
    All,
    List(Vec<String>),
}

/// What may be written for `channels` in a parameter file.
#[derive(Deserialize)]
#[serde(untagged)]
enum ChannelsText {
    Word(String),
    List(Vec<String>),
}

impl TryFrom<ChannelsText> for ChannelsConfig {
    type Error = String;

    fn try_from(text: ChannelsText) -> Result<Self, String> {
        match text {
            ChannelsText::Word(word) if word == "all" => Ok(ChannelsConfig::All),
            ChannelsText::Word(word) => Err(format!(
                "channels must be \"all\" or a list of channel names, not {word:?}"
            )),
            ChannelsText::List(names) => Ok(ChannelsConfig::List(names)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputConfig {
    /// Also write the correlator table to this file; relative paths are taken from the
    /// parameter file's directory.
    pub file: Option<PathBuf>,
}

impl std::fmt::Display for GaugeSmearingConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (name, rho, steps, spatial_only) = match self {
            Self::Stout {
                rho,
                steps,
                spatial_only,
            } => ("stout", rho, steps, spatial_only),
            Self::Ape {
                rho,
                steps,
                spatial_only,
                ..
            } => ("APE", rho, steps, spatial_only),
        };
        let links = if *spatial_only { ", spatial links" } else { "" };
        write!(f, "{name} (rho = {rho}, steps = {steps}{links})")
    }
}
