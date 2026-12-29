//! The sections of a parameter file and their defaults.

use super::*;

/// The whole file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    #[serde(rename = "Main")]
    pub main: MainBlock,
    #[serde(rename = "Gauge")]
    pub gauge: GaugeBlock,
    #[serde(rename = "Fopr")]
    pub fopr: FoprBlock,
    #[serde(rename = "Solver")]
    pub solver: SolverBlock,
    /// The multigrid, used when `Solver.preconditioner_type` is `MG`; it may stay in the
    /// file when it is not (switching is one keyword).
    #[serde(rename = "MultiGrid")]
    pub multigrid: Option<MultigridBlock>,
    /// The `MultiGrid` block from a file of its own (holding a `MultiGrid:` section), to
    /// share one multigrid among many parameter files; relative to this file's directory.
    /// A `MultiGrid` block in this file takes precedence.
    #[serde(rename = "MultiGrid_file")]
    pub(crate) multigrid_file: Option<PathBuf>,
    /// With a source, the propagator is solved for and the meson correlators and the
    /// residual mass are printed; without one, random right-hand sides are solved.
    #[serde(rename = "Source")]
    pub source: Option<SourceBlock>,
    /// Wilson and clover: further quarks, each with its own `Fopr` and `Source` (`Fopr` and
    /// `Source` at the top are the first quark). The solver is the same for all of them;
    /// correlators are printed for every pair (i, j), i ≤ j.
    #[serde(rename = "Quark_2")]
    pub(crate) quark_2: Option<QuarkBlock>,
    #[serde(rename = "Quark_3")]
    pub(crate) quark_3: Option<QuarkBlock>,
    #[serde(rename = "Quark_4")]
    pub(crate) quark_4: Option<QuarkBlock>,
    /// Wilson and clover: fix the gauge of the configuration before anything else.
    #[serde(rename = "GaugeFixing")]
    pub(crate) gauge_fixing: Option<GaugeFixingBlock>,
    /// Wilson and clover: the meson channels to print (`channels: all`, the default, or a
    /// list of names).
    #[serde(rename = "Measure", default)]
    pub measure: MeasureConfig,
    /// Wilson and clover: also write the table to `file`.
    #[serde(rename = "Output", default)]
    pub output: OutputConfig,
    /// Gauge smearing: the fermion operator is made of smeared links. (The smearing of
    /// sources, operator smearing, is a `Source.source_type`.)
    #[serde(rename = "GaugeSmearing")]
    pub gauge_smearing: Option<GaugeSmearingBlock>,
    /// Bridge++'s blocks for gauge smearing, refused because `Smear` does not say what is
    /// smeared; see `GaugeSmearing`.
    #[serde(rename = "Smear", default)]
    pub(super) bridge_smear: Option<serde::de::IgnoredAny>,
    #[serde(rename = "Director_Smear", default)]
    pub(super) bridge_director_smear: Option<serde::de::IgnoredAny>,
    #[serde(rename = "Projection", default)]
    pub(super) bridge_projection: Option<serde::de::IgnoredAny>,
    /// Filled when the file is read and checked: blocks given but not used.
    #[serde(skip)]
    pub(super) notes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MainBlock {
    pub lattice_size: [usize; NDim],
    #[serde(default = "one_grid")]
    pub grid_size: [usize; NDim],
    #[serde(default = "cpu")]
    pub backend: Backend,
    /// Sites per SIMD register with `backend: simd`.
    #[serde(default = "four")]
    pub simd_lanes: usize,
    #[serde(default = "general")]
    pub(crate) verbose_level: VerboseLevel,
    /// Threads of each process; without it `RAYON_NUM_THREADS`, or every core.
    #[serde(default)]
    pub(crate) cpu_thread: Option<usize>,
    /// Whose formulas count the Flop of the report: `quda` (the default) or `bridge`.
    #[serde(default)]
    pub(crate) flop_scheme: crate::meter::FlopScheme,
}

impl MainBlock {
    /// What `backend : cuda_bridge` needs of every run. `several`: whether the run can be on
    /// several processes, each with its device.
    pub(super) fn check_cuda_bridge(&self, several: bool) -> Result<(), CliError> {
        if !cfg!(feature = "cuda-bridge") {
            return Err(invalid(
                "Main.backend cuda_bridge needs a program built with the feature cuda-bridge"
                    .into(),
            ));
        }
        if self.grid_size != [1; NDim] {
            if !several {
                return Err(invalid(
                    "Main.backend cuda_bridge: this run is on one process on the device so far (the domain-wall solves without the multigrid and the eigensolvers of domain-wall fermions run on several); leave Main.grid_size out".into(),
                ));
            }
            let local: Vec<usize> = (0..NDim)
                .map(|mu| self.lattice_size[mu] / self.grid_size[mu].max(1))
                .collect();
            if local.iter().any(|l| l % 2 != 0) {
                return Err(invalid(format!(
                    "Main.grid_size {:?}: the local lattice {local:?} of a process must have even extents on the device",
                    self.grid_size
                )));
            }
        }
        if !self.lattice_size[0].is_multiple_of(2) {
            return Err(invalid(
                "Main.backend cuda_bridge needs an even extent in x".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GaugeBlock {
    #[serde(default = "text")]
    pub gauge_config_type_input: GaugeType,
    /// Relative to the parameter file's directory.
    pub config_filename_input: PathBuf,
    /// How the operators of the device keep the links: `auto`, `12` or `18` (`Su3Recon`).
    #[serde(default)]
    pub su3_recon: Su3Recon,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoprBlock {
    pub fermion_type: FermionType,
    #[serde(default = "dirac")]
    pub(crate) gamma_matrix_type: GammaType,
    /// Wilson and clover: κ.
    pub hopping_parameter: Option<f64>,
    /// Clover: c_SW.
    pub clover_coefficient: Option<f64>,
    /// Domain-wall: the quark mass, the height of the wall and Ls (the keys after it are
    /// domain-wall only too).
    pub quark_mass: Option<f64>,
    #[serde(
        default = "unit",
        rename = "quark_mass_PauliVillars",
        alias = "quark_mass_pauli_villars"
    )]
    pub(crate) quark_mass_pauli_villars: f64,
    pub domain_wall_height: Option<f64>,
    pub extent_of_5th_dimension: Option<usize>,
    #[serde(default = "mobius_b")]
    pub coefficient_b: f64,
    #[serde(default = "mobius_c")]
    pub coefficient_c: f64,
    /// [x, y, z, t]: 1 periodic, −1 antiperiodic, 0 Dirichlet (Wilson and clover).
    #[serde(default = "antiperiodic_time")]
    pub boundary_condition: [i32; NDim],
    /// Neff's α (1: the plain operator). It cancels in `operator_type: PV_right`.
    #[serde(default = "unit")]
    pub neff_alpha: f64,
    /// α of the Pauli-Villars operator. 1 by default: on 12⁴ α in D alone is what helps the
    /// multigrid (the working log (branch `notes`)).
    #[serde(
        default = "unit",
        rename = "neff_alpha_PauliVillars",
        alias = "neff_alpha_pauli_villars"
    )]
    pub(crate) neff_alpha_pauli_villars: f64,
}

/// A further quark of a Wilson or clover run.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct QuarkBlock {
    #[serde(rename = "Fopr")]
    pub fopr: FoprBlock,
    #[serde(rename = "Source")]
    pub source: SourceBlock,
}

/// Gauge fixing, with the keys of Bridge++; the defaults are those of its test
/// `Spectrum_Clover_Hadron2ptFunction`.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GaugeFixingBlock {
    pub gauge_fixing_type: GaugeFixingType,
    #[serde(default = "fixing_iterations")]
    pub maximum_number_of_iteration: usize,
    /// Sweeps without overrelaxation at the start and after every reset.
    #[serde(default = "fixing_naive")]
    pub(crate) number_of_naive_iteration: usize,
    /// The violation is measured every this many sweeps.
    #[serde(default = "fixing_interval")]
    pub(crate) interval_of_measurement: usize,
    /// Time slices not converged after this many sweeps get a random gauge transformation.
    #[serde(default = "fixing_reset")]
    pub(crate) iteration_to_reset: usize,
    /// Stop when the violation is below this on every time slice.
    #[serde(default = "fixing_criterion")]
    pub convergence_criterion_squared: f64,
    #[serde(default = "fixing_overrelaxation")]
    pub overrelaxation_parameter: f64,
    /// Seed of the random gauge transformations of a reset.
    #[serde(default = "fixing_seed")]
    pub seed: u64,
}

fn fixing_iterations() -> usize {
    CoulombParams::default().max_iterations
}
fn fixing_naive() -> usize {
    CoulombParams::default().naive_iterations
}
fn fixing_interval() -> usize {
    CoulombParams::default().measure_interval
}
fn fixing_reset() -> usize {
    CoulombParams::default().reset_interval
}
fn fixing_criterion() -> f64 {
    CoulombParams::default().tolerance_sqr
}
fn fixing_overrelaxation() -> f64 {
    CoulombParams::default().overrelaxation
}
fn fixing_seed() -> u64 {
    CoulombParams::default().seed
}

impl GaugeFixingBlock {
    pub fn to_config(self) -> GaugeFixingConfig {
        GaugeFixingConfig::Coulomb {
            tolerance_squared: self.convergence_criterion_squared,
            max_iterations: self.maximum_number_of_iteration,
            naive_iterations: self.number_of_naive_iteration,
            measure_interval: self.interval_of_measurement,
            reset_interval: self.iteration_to_reset,
            overrelaxation: self.overrelaxation_parameter,
            seed: self.seed,
        }
    }
}

/// A solver: the outer one, or that of a coarse factor of a multigrid level.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolverBlock {
    pub solver_type: SolverType,
    /// The outer solver only; by default `Normal_left` for CG and `PV_right` otherwise.
    pub operator_type: Option<OperatorType>,
    /// GCR: the directions kept (memory 2k + 4 vectors); FGMRES: its Krylov space.
    #[serde(default = "two")]
    pub number_of_kept_directions: usize,
    #[serde(default = "iterations")]
    pub maximum_number_of_iteration: usize,
    #[serde(default)]
    pub maximum_number_of_restart: usize,
    pub convergence_criterion_squared: f64,
    #[serde(default = "no_preconditioner")]
    pub preconditioner_type: PreconditionerType,
    #[serde(rename = "Chebyshev")]
    pub chebyshev: Option<ChebyshevBlock>,
    /// The outer solver, CG on `Normal_left` without a preconditioner, on `cuda_bridge`:
    /// `mixed` is CG in single precision with reliable updates in double precision; double by
    /// default.
    pub precision: Option<SolverPrecision>,
    /// Mixed precision: the fall of |r|² in single precision after which the solution and the
    /// residual are made again in double precision (a reliable update), 1e-2.
    pub convergence_criterion_squared_inner: Option<f64>,
    /// `Coarse_Solver_PV` with `solver_type: CG`: ε of the regularized normal equations
    /// (A†A + ε) w = A† g of the Pauli-Villars factor.
    #[serde(default)]
    pub tikhonov_epsilon: f64,
}

/// A file holding only the multigrid block.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct MultigridFile {
    #[serde(rename = "MultiGrid")]
    pub(super) multigrid: MultigridBlock,
}

keyword_enum! {
    pub enum GaugeSmearType {
        /// Stout smearing (Bridge++: `Smear_APE` with `Projection_Stout_SU3`).
        Stout => ["Stout", "Stout_SU3"],
        /// APE smearing projected to SU(3) by maximizing the trace (Bridge++: `Smear_APE` with
        /// `Projection_Maximum_SU_N`).
        Ape => ["APE"],
    }
}

/// Gauge smearing: `number_of_smearing` steps of `smear_type` with weight `rho_uniform` in
/// every plane (or in the spatial planes only). Checked when read (`GaugeSmearingKeys`).
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(try_from = "GaugeSmearingKeys")]
pub struct GaugeSmearingBlock {
    pub smear_type: GaugeSmearType,
    pub rho_uniform: f64,
    pub number_of_smearing: usize,
    pub spatial_only: bool,
    /// APE: the projection to SU(3) (Bridge++'s `Projection_Maximum_SU_N` keys).
    pub(crate) convergence_criterion: f64,
    pub maximum_number_of_iteration: usize,
}

/// The keys of a `GaugeSmearing` block as written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GaugeSmearingKeys {
    smear_type: GaugeSmearType,
    rho_uniform: f64,
    number_of_smearing: usize,
    #[serde(default)]
    spatial_only: bool,
    convergence_criterion: Option<f64>,
    maximum_number_of_iteration: Option<usize>,
}

impl TryFrom<GaugeSmearingKeys> for GaugeSmearingBlock {
    type Error = String;

    fn try_from(k: GaugeSmearingKeys) -> Result<Self, String> {
        if !k.rho_uniform.is_finite() {
            return Err(format!(
                "GaugeSmearing.rho_uniform: a number, got {}",
                k.rho_uniform
            ));
        }
        let ape = k.smear_type == GaugeSmearType::Ape;
        if !ape && (k.convergence_criterion.is_some() || k.maximum_number_of_iteration.is_some()) {
            return Err(
                "GaugeSmearing: convergence_criterion and maximum_number_of_iteration \
                 are for smear_type APE (its projection to SU(3))"
                    .into(),
            );
        }
        let block = Self {
            smear_type: k.smear_type,
            rho_uniform: k.rho_uniform,
            number_of_smearing: k.number_of_smearing,
            spatial_only: k.spatial_only,
            convergence_criterion: k.convergence_criterion.unwrap_or(1.0e-15),
            maximum_number_of_iteration: k.maximum_number_of_iteration.unwrap_or(100),
        };
        if ape
            && (block.convergence_criterion.is_nan()
                || block.convergence_criterion <= 0.0
                || block.maximum_number_of_iteration == 0)
        {
            return Err(
                "GaugeSmearing: convergence_criterion and maximum_number_of_iteration \
                 must be positive"
                    .into(),
            );
        }
        Ok(block)
    }
}

impl GaugeSmearingBlock {
    pub fn to_config(&self) -> GaugeSmearingConfig {
        match self.smear_type {
            GaugeSmearType::Stout => GaugeSmearingConfig::Stout {
                rho: self.rho_uniform,
                steps: self.number_of_smearing,
                spatial_only: self.spatial_only,
            },
            GaugeSmearType::Ape => GaugeSmearingConfig::Ape {
                rho: self.rho_uniform,
                steps: self.number_of_smearing,
                spatial_only: self.spatial_only,
                tolerance: self.convergence_criterion,
                max_iterations: self.maximum_number_of_iteration,
            },
        }
    }
}

/// The source of the propagator.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceBlock {
    #[serde(default = "local")]
    pub source_type: SourceType,
    /// [x, y, z, t]
    #[serde(default)]
    pub source_position: [usize; NDim],
    /// `Exponential`: the wave function exp(−slope r^power).
    pub slope: Option<f64>,
    pub power: Option<f64>,
    /// Columns of the propagator solved at once (1 to 12): more share the coarse
    /// operator reads, fewer need less memory.
    #[serde(default = "one")]
    pub number_of_rhs_per_solve: usize,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChebyshevBlock {
    #[serde(default = "preconditioner_steps")]
    pub number_of_steps: usize,
    /// The polynomial is small on [hi/ratio, hi], hi = 1.1 |λ_max|.
    #[serde(default = "preconditioner_ratio")]
    pub interval_ratio: f64,
}

impl Default for ChebyshevBlock {
    fn default() -> Self {
        Self {
            number_of_steps: preconditioner_steps(),
            interval_ratio: preconditioner_ratio(),
        }
    }
}

/// The Chebyshev preconditioner of the outer solver: 5 steps on [hi/30, hi] (the multigrid
/// smoother has defaults of its own).
fn preconditioner_steps() -> usize {
    5
}
fn preconditioner_ratio() -> f64 {
    30.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultigridBlock {
    /// The precision of the coarse solves (`coarse_precision()`), as the file gives it.
    #[serde(rename = "coarse_precision")]
    pub(crate) coarse_precision_given: Option<CoarsePrecision>,
    /// The precision of the multigrid above the coarse lattice, its setup and its cycle (the
    /// outer solver is in double precision either way), as given (`fine_precision()`).
    #[serde(rename = "fine_precision")]
    pub(crate) fine_precision_given: Option<PrecisionType>,
    /// On a device: how the prolongation is kept, the largest thing of the multigrid: in half
    /// precision unless this says single. The coarse operators are built from it as it is kept.
    #[serde(rename = "basis_precision")]
    pub(crate) basis_precision_given: Option<BasisPrecision>,
    /// The prolongation of the domain-wall multigrid: shared unless this says split.
    #[serde(rename = "basis")]
    pub(crate) basis_given: Option<BasisChoice>,
    #[serde(rename = "Setup", default)]
    pub setup: SetupBlock,
    #[serde(rename = "Smoother", default)]
    pub smoother: SmootherBlock,
    /// Domain-wall fermions, shared basis: least squares after the solve of the quark factor.
    #[serde(rename = "Least_Squares", default)]
    pub(crate) least_squares: LeastSquaresBlock,
    #[serde(rename = "MultiGrid_Level1")]
    pub(crate) level1: LevelBlock,
    /// Levels below the coarse lattice, for the solves of the quark factor P†DP.
    #[serde(rename = "MultiGrid_Level2")]
    pub(crate) level2: Option<SubLevelBlock>,
    #[serde(rename = "MultiGrid_Level3")]
    pub(crate) level3: Option<SubLevelBlock>,
    #[serde(rename = "MultiGrid_Level4")]
    pub(crate) level4: Option<SubLevelBlock>,
    /// The levels below the coarse lattice also for the solves of the second factor
    /// P†D_PV†P (with MINRES for that factor).
    #[serde(default)]
    pub levels_for_pauli_villars: bool,
}

impl MultigridBlock {
    /// Single unless the file says half or double.
    pub fn coarse_precision(&self) -> CoarsePrecision {
        self.coarse_precision_given
            .unwrap_or(CoarsePrecision::Single)
    }

    pub fn fine_precision(&self) -> PrecisionType {
        self.fine_precision_given.unwrap_or(PrecisionType::Single)
    }

    /// Shared unless the file says split.
    pub fn basis(&self) -> BasisChoice {
        self.basis_given.unwrap_or(BasisChoice::Shared)
    }

    /// Half unless the file says single.
    pub fn basis_precision(&self) -> BasisPrecision {
        self.basis_precision_given.unwrap_or(BasisPrecision::Half)
    }

    /// The super-block sizes of the levels below the coarse lattice, in order.
    pub fn super_blocks(&self) -> Vec<usize> {
        [&self.level2, &self.level3, &self.level4]
            .into_iter()
            .map_while(|l| l.as_ref().map(|l| l.super_block_size))
            .collect()
    }

    /// Keys of the domain-wall multigrid given other than their defaults, which Wilson and
    /// clover fermions do not use.
    pub(crate) fn unused_by_wilson(&self) -> Vec<&'static str> {
        let (s, d) = (&self.setup, self.level1.coarse_d.as_ref());
        let levels = [&self.level2, &self.level3].into_iter().flatten();
        let mut unused = Vec::new();
        for (key, given) in [
            (
                "Setup.filter_number_of_vectors",
                s.filter_number_of_vectors != filter_vectors(),
            ),
            ("Setup.filter_number_of_rounds", s.filter_number_of_rounds != two()),
            ("Setup.filter_number_in_block", s.filter_number_in_block != four()),
            (
                "Setup.bootstrap_number_of_steps",
                s.bootstrap_number_of_steps != four(),
            ),
            (
                "Setup.bootstrap_coarse_convergence_criterion_squared",
                s.bootstrap_coarse_convergence_criterion_squared.is_some(),
            ),
            ("Smoother.interval_ratio", self.smoother.interval_ratio != cheb_ratio()),
            ("Least_Squares", self.least_squares.number_of_directions != 0),
            (
                "MultiGrid_Level2/3.bootstrap_rounds, bootstrap_iterations",
                levels
                    .clone()
                    .any(|l| l.bootstrap_rounds != one() || l.bootstrap_iterations != four()),
            ),
            (
                "MultiGrid_Level1.Coarse_Solver_D.preconditioner_type, operator_type, precision, tikhonov_epsilon",
                d.is_some_and(|d| {
                    d.preconditioner_type != no_preconditioner()
                        || d.operator_type.is_some()
                        || d.precision.is_some()
                        || d.tikhonov_epsilon != 0.0
                }),
            ),
        ] {
            if given {
                unused.push(key);
            }
        }
        unused
    }

    /// Keys of the Wilson and clover multigrid that domain-wall fermions do not use.
    pub(crate) fn unused_by_domain_wall(&self) -> Vec<&'static str> {
        let sm = &self.smoother;
        [
            (
                "MultiGrid_Level1.precondition_diagonal",
                self.level1.precondition_diagonal,
            ),
            ("Smoother.number_of_cycles", sm.number_of_cycles.is_some()),
            (
                "Smoother.convergence_criterion_squared",
                sm.convergence_criterion_squared.is_some(),
            ),
            ("Smoother.pre_smoothing", sm.pre_smoothing),
        ]
        .into_iter()
        .filter_map(|(key, given)| given.then_some(key))
        .collect()
    }

    /// The refinement of the test vectors on the lattice of each level below the coarse
    /// one, in the same order.
    pub(crate) fn level_bootstrap(&self) -> Vec<LevelBootstrap> {
        [&self.level2, &self.level3, &self.level4]
            .into_iter()
            .map_while(|l| {
                l.as_ref().map(|l| LevelBootstrap {
                    rounds: l.bootstrap_rounds,
                    iterations: l.bootstrap_iterations,
                })
            })
            .collect()
    }
}

/// A level below the coarse lattice: super-blocks of `super_block_size` sites of the level
/// above in every direction, with block-Jacobi smoothing; the last level is solved exactly
/// (densely, so it has to be small: two test vectors per test vector of level 1 and
/// chirality on each of its sites).
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SubLevelBlock {
    pub super_block_size: usize,
    /// Before the next level is built from the test vectors on this level's lattice, they
    /// are refined by inverse iteration with this level's operator: this many rounds (1 by
    /// default; it costs seconds and no coarse applications) of ...
    #[serde(default = "one")]
    pub(crate) bootstrap_rounds: usize,
    /// ... this many GCR steps preconditioned by the level's V-cycle. With the bootstrap
    /// basis the vectors are smooth only within blocks; a level of few super-blocks below
    /// needs them closer to the low modes.
    #[serde(default = "four")]
    pub(crate) bootstrap_iterations: usize,
}

/// `bootstrap_number_of_rounds`: a number, or the word `auto` (checked when the file is read).
/// Any other value is kept as `Other`, so that the check refuses it with the key named.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum BootstrapRounds {
    Number(usize),
    Word(String),
    Other(serde_yaml_ng::Value),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetupBlock {
    /// Chebyshev-filtered subspace iteration on Ã†Ã: vectors, rounds, vectors at a time.
    #[serde(default = "filter_vectors")]
    pub filter_number_of_vectors: usize,
    #[serde(default = "two")]
    pub filter_number_of_rounds: usize,
    #[serde(default = "four")]
    pub filter_number_in_block: usize,
    /// The multigrid bootstrap after it: rounds, FGMRES steps per vector and round. Domain-wall
    /// fermions: without this key the rounds end on `bootstrap_convergence_criterion_squared`, at most 8; with it, exactly
    /// this many; `auto` is the same as no key. Wilson and clover: the setup iterations of Bridge++ (4 by default).
    pub bootstrap_number_of_rounds: Option<BootstrapRounds>,
    /// Domain-wall fermions: the rounds end once a few steps with the cycle solve the lowest Ritz
    /// vector to this |r|²/|b|² (0.03 by default). Refused with a number of rounds, which are all
    /// done.
    pub bootstrap_convergence_criterion_squared: Option<f64>,
    /// The key of the rule before; refused, naming the one above.
    pub(crate) bootstrap_minimum_gain: Option<f64>,
    /// Domain-wall propagator solves with GCR: where GCR stalls, one more round of the
    /// bootstrap and the solve goes on from its solution, up to this many rounds in all. Needs
    /// a number of rounds in `bootstrap_number_of_rounds`, no gain.
    pub bootstrap_maximum_number_of_rounds: Option<usize>,
    #[serde(default = "four")]
    pub bootstrap_number_of_steps: usize,
    /// Domain-wall fermions: where the coarse solves of the bootstrap's cycle stop, both factors;
    /// without it where those of the solve do.
    pub(crate) bootstrap_coarse_convergence_criterion_squared: Option<f64>,
    #[serde(default = "setup_seed")]
    pub seed: u64,
    /// Low modes of Ã from a checkpoint file instead of the filter (see `app::mdwf`).
    pub(crate) checkpoint: Option<PathBuf>,
}

impl Default for SetupBlock {
    fn default() -> Self {
        Self {
            filter_number_of_vectors: filter_vectors(),
            filter_number_of_rounds: two(),
            filter_number_in_block: four(),
            bootstrap_number_of_rounds: None,
            bootstrap_convergence_criterion_squared: None,
            bootstrap_minimum_gain: None,
            bootstrap_maximum_number_of_rounds: None,
            bootstrap_number_of_steps: four(),
            bootstrap_coarse_convergence_criterion_squared: None,
            seed: setup_seed(),
            checkpoint: None,
        }
    }
}

/// The smoother. Its type defaults to Chebyshev for domain-wall fermions and to SAP for
/// Wilson and clover; `number_of_steps` is the degree of the polynomial, the
/// minimal-residual steps per block of SAP, or the m of GMRES(m).
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SmootherBlock {
    pub smoother_type: Option<SmootherType>,
    pub number_of_steps: Option<usize>,
    #[serde(default = "cheb_ratio")]
    pub interval_ratio: f64,
    /// SAP: cycles.
    pub(crate) number_of_cycles: Option<usize>,
    /// GMRES: an earlier stop at this |r|²/|b|².
    pub convergence_criterion_squared: Option<f64>,
    /// Wilson and clover: smooth before the coarse correction too, instead of starting the
    /// cycle from x = b.
    #[serde(default)]
    pub pre_smoothing: bool,
}

impl Default for SmootherBlock {
    fn default() -> Self {
        Self {
            smoother_type: None,
            number_of_steps: None,
            interval_ratio: cheb_ratio(),
            number_of_cycles: None,
            convergence_criterion_squared: None,
            pre_smoothing: false,
        }
    }
}

/// The least squares on the lowest directions of the quark coarse operator (`LeastSquaresParams`).
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct LeastSquaresBlock {
    /// 0 (the default) leaves the least squares out.
    pub number_of_directions: usize,
    pub number_of_rounds: usize,
    pub convergence_criterion_squared: f64,
    pub minimum_ratio: f64,
    pub minimum_image: f64,
}

impl Default for LeastSquaresBlock {
    fn default() -> Self {
        let default = LeastSquaresParams::default();
        Self {
            number_of_directions: default.directions,
            number_of_rounds: default.rounds,
            convergence_criterion_squared: default.tolerance_sqr,
            minimum_ratio: default.minimum_ratio,
            minimum_image: default.minimum_image,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LevelBlock {
    pub block_size: [usize; NDim],
    /// 32 by default for domain-wall fermions, 16 (Bridge++) for Wilson and clover.
    pub number_of_test_vectors: Option<usize>,
    /// Wilson and clover: the coarse operator multiplied by the inverses of its diagonal
    /// blocks (then solved on the whole coarse lattice).
    #[serde(default)]
    pub precondition_diagonal: bool,
    /// The quark factor P†DP (Wilson, clover: the coarse operator).
    #[serde(rename = "Coarse_Solver_D")]
    pub coarse_d: Option<SolverBlock>,
    /// Domain-wall: the second factor P†D_PV†P, or P†D†P with `operator_type: Normal_left`.
    #[serde(rename = "Coarse_Solver_PV")]
    pub coarse_pv: Option<SolverBlock>,
}

impl LevelBlock {
    pub fn test_vectors(&self, domain_wall: bool) -> usize {
        self.number_of_test_vectors
            .unwrap_or(if domain_wall { test_vectors() } else { 16 })
    }

    /// The coarse solver of the quark factor; the defaults are those of the domain-wall
    /// log, or of the Bridge++ clover multigrid (BiCGStab to 2e-3, at most 200 iterations).
    pub(crate) fn solver_d(&self, domain_wall: bool) -> SolverBlock {
        self.coarse_d.clone().unwrap_or_else(|| {
            if domain_wall {
                coarse_d()
            } else {
                SolverBlock {
                    convergence_criterion_squared: 2e-3,
                    maximum_number_of_iteration: 200,
                    ..coarse_d()
                }
            }
        })
    }

    pub(crate) fn solver_pv(&self) -> SolverBlock {
        self.coarse_pv.clone().unwrap_or_else(coarse_pv)
    }
}

impl SetupBlock {
    /// The rounds of the domain-wall bootstrap and the tolerance of the probe that ends them
    /// (`BootstrapParams`): a number of rounds is done exactly; otherwise the probe ends them.
    pub(crate) fn domain_wall_rounds(&self) -> (usize, Option<f64>) {
        let default = BootstrapParams::automatic();
        match self.number_of_rounds() {
            Some(rounds) => (rounds, None),
            None => (
                default.rounds,
                self.bootstrap_convergence_criterion_squared
                    .or(default.probe_tolerance_sqr),
            ),
        }
    }

    /// The setup iterations of the multigrid of Wilson and clover fermions.
    pub fn rounds(&self) -> usize {
        self.number_of_rounds().unwrap_or(4)
    }

    /// The number `bootstrap_number_of_rounds` gives, also written in quotes; none without the
    /// key or with `auto`.
    pub(crate) fn number_of_rounds(&self) -> Option<usize> {
        match &self.bootstrap_number_of_rounds {
            Some(BootstrapRounds::Number(n)) => Some(*n),
            Some(BootstrapRounds::Word(w)) => w.trim().parse().ok(),
            _ => None,
        }
    }

    /// Whether `bootstrap_number_of_rounds` is the word `auto`, in any case; another word is
    /// refused.
    pub(crate) fn rounds_auto(&self, at: &str) -> Result<bool, CliError> {
        let refused = |w: &str| {
            CliError::Invalid(format!(
                "{at}.Setup.bootstrap_number_of_rounds : {w} is neither a number of rounds nor auto (write 0, 1, 2, ... or auto; with auto the rounds end on bootstrap_convergence_criterion_squared)"
            ))
        };
        match &self.bootstrap_number_of_rounds {
            Some(BootstrapRounds::Word(w)) if w.trim().eq_ignore_ascii_case("auto") => Ok(true),
            Some(BootstrapRounds::Word(w)) if w.trim().parse::<usize>().is_ok() => Ok(false),
            Some(BootstrapRounds::Word(w)) => Err(refused(w)),
            Some(BootstrapRounds::Other(v)) => Err(refused(
                serde_yaml_ng::to_string(v).unwrap_or_default().trim(),
            )),
            _ => Ok(false),
        }
    }
}

impl FoprBlock {
    /// The domain-wall quark mass (checked to be there when the file is read).
    pub fn mass(&self) -> f64 {
        self.quark_mass.expect("checked for domain-wall fermions")
    }

    /// Ls.
    pub fn ls(&self) -> usize {
        self.extent_of_5th_dimension
            .expect("checked for domain-wall fermions")
    }

    /// The domain-wall operator at `mass` (α = 1; set α with `Mdwf::set_alpha`).
    pub fn mdwf(&self, mass: f64) -> MdwfParams {
        MdwfParams {
            ls: self.ls(),
            m5: self
                .domain_wall_height
                .expect("checked for domain-wall fermions"),
            mass,
            b: self.coefficient_b,
            c: self.coefficient_c,
            boundary: self.boundary(),
        }
    }

    /// The boundary conditions as the internal parameter structures hold them.
    pub(in crate::app) fn boundary_config(&self) -> [BoundaryConfig; NDim] {
        self.boundary().map(|b| match b {
            Boundary::Antiperiodic => BoundaryConfig::Antiperiodic,
            Boundary::Dirichlet => BoundaryConfig::Dirichlet,
            _ => BoundaryConfig::Periodic,
        })
    }

    pub(super) fn boundary(&self) -> [Boundary; NDim] {
        self.boundary_condition.map(|b| match b {
            0 => Boundary::Dirichlet,
            b if b < 0 => Boundary::Antiperiodic,
            _ => Boundary::Periodic,
        })
    }
}

fn local() -> SourceType {
    SourceType::Local
}
fn one() -> usize {
    1
}
fn one_grid() -> [usize; NDim] {
    [1; NDim]
}
fn cpu() -> Backend {
    Backend::Cpu
}
fn general() -> VerboseLevel {
    VerboseLevel::General
}
fn text() -> GaugeType {
    GaugeType::Text
}
fn dirac() -> GammaType {
    GammaType::Dirac
}
fn unit() -> f64 {
    1.0
}
fn mobius_b() -> f64 {
    1.5
}
fn mobius_c() -> f64 {
    0.5
}
fn antiperiodic_time() -> [i32; NDim] {
    [1, 1, 1, -1]
}
fn two() -> usize {
    2
}
fn four() -> usize {
    4
}
fn iterations() -> usize {
    2000
}
fn no_preconditioner() -> PreconditionerType {
    PreconditionerType::None
}
pub(super) fn cheb_steps() -> usize {
    PvEoParams::default().chebyshev_steps
}
fn cheb_ratio() -> f64 {
    PvEoParams::default().chebyshev_ratio
}
fn filter_vectors() -> usize {
    LowModeParams::default().vectors
}
fn setup_seed() -> u64 {
    LowModeParams::default().seed
}
fn test_vectors() -> usize {
    32
}
fn coarse_block(solver_type: SolverType) -> SolverBlock {
    SolverBlock {
        solver_type,
        operator_type: None,
        number_of_kept_directions: 2,
        maximum_number_of_iteration: PvEoParams::default().coarse_max_iterations,
        maximum_number_of_restart: 0,
        convergence_criterion_squared: PvEoParams::default().coarse_tolerance_sqr,
        preconditioner_type: PreconditionerType::None,
        chebyshev: None,
        precision: None,
        convergence_criterion_squared_inner: None,
        tikhonov_epsilon: 0.0,
    }
}
fn coarse_d() -> SolverBlock {
    coarse_block(SolverType::BiCgStab)
}
/// The Pauli-Villars factor by CG on its regularized normal equations, ε = 1e-3.
fn coarse_pv() -> SolverBlock {
    SolverBlock {
        tikhonov_epsilon: 1e-3,
        ..coarse_block(SolverType::Cg)
    }
}

impl SolverBlock {
    /// The operator the outer solver works on.
    pub fn operator(&self) -> OperatorType {
        self.operator_type.unwrap_or(match self.solver_type {
            SolverType::Cg => OperatorType::NormalLeft,
            _ => OperatorType::PvRight,
        })
    }

    pub fn stop(&self) -> Stop {
        Stop {
            tolerance_sqr: self.convergence_criterion_squared,
            max_iterations: self.maximum_number_of_iteration,
            max_restarts: self.maximum_number_of_restart,
        }
    }

    /// Solve A x = b with the solver this block names, `m` its preconditioner; `x` holds the
    /// initial guess. `a` is told of every step (`LinearFn::solver_step`).
    pub fn solve<V: crate::Vector>(
        &self,
        a: &mut dyn crate::LinearFn<V>,
        m: Option<&mut dyn crate::LinearFn<V>>,
        x: &mut V,
        b: &V,
    ) -> Result<crate::solver::SolveInfo, crate::solver::SolveError> {
        self.solve_with(self.stop(), a, m, x, b)
    }

    /// `solve` with the stopping rule `stop` in place of the block's own.
    pub fn solve_with<V: crate::Vector>(
        &self,
        stop: Stop,
        a: &mut dyn crate::LinearFn<V>,
        m: Option<&mut dyn crate::LinearFn<V>>,
        x: &mut V,
        b: &V,
    ) -> Result<crate::solver::SolveInfo, crate::solver::SolveError> {
        use crate::solver::{BiCgStab, BlockGcr, Cg, Fgmres, Gcr, Solver};
        let k = self.number_of_kept_directions;
        match self.solver_type {
            SolverType::Gcr => Gcr::new(stop, k).solve(a, m, x, b),
            SolverType::BlockGcr => BlockGcr::new(stop, k).solve(a, m, x, b),
            SolverType::BiCgStab => BiCgStab::new(stop).solve(a, m, x, b),
            // FGMRES restarts after k directions; its iterations count the restarts.
            SolverType::Fgmres => Fgmres::new(Stop {
                max_iterations: k,
                max_restarts: stop.max_iterations / k.max(1),
                ..stop
            })
            .solve(a, m, x, b),
            SolverType::Cg => Cg::new(stop).solve(a, m, x, b),
            SolverType::Minres => unreachable!("refused when the file is read"),
        }
    }

    /// The block of the preconditioner chosen must be there; the blocks of the others may
    /// stay in the file (switching is one keyword) and are named in the notes.
    pub(super) fn check_preconditioner(
        &self,
        name: &str,
        mg: bool,
        notes: &mut Vec<String>,
    ) -> Result<(), CliError> {
        let cheb = self.chebyshev.is_some();
        let chosen = self.preconditioner_type;
        if chosen == PreconditionerType::Multigrid && !mg {
            return Err(invalid(format!(
                "{name}: preconditioner_type is MG but there is neither a MultiGrid block nor a MultiGrid_file"
            )));
        }
        if mg && chosen != PreconditionerType::Multigrid {
            notes.push(format!(
                "the MultiGrid block is not used ({name}.preconditioner_type: {chosen})"
            ));
        }
        if cheb && chosen != PreconditionerType::Chebyshev {
            notes.push(format!(
                "{name}: the Chebyshev block is not used (preconditioner_type: {chosen})"
            ));
        }
        Ok(())
    }

    /// Mixed precision: the fall of |r|² between reliable updates, `None` in double precision.
    pub fn mixed(&self) -> Option<f64> {
        (self.precision == Some(SolverPrecision::Mixed))
            .then(|| self.convergence_criterion_squared_inner.unwrap_or(1e-2))
    }

    /// The precision keys: mixed for CG on `Normal_left` without a preconditioner.
    pub(super) fn check_precision(&self, name: &str) -> Result<(), CliError> {
        if self.mixed().is_none() {
            if self.convergence_criterion_squared_inner.is_some() {
                return Err(invalid(format!(
                    "{name}.convergence_criterion_squared_inner: for precision mixed"
                )));
            }
            return Ok(());
        }
        if self.solver_type != SolverType::Cg
            || self.operator() != OperatorType::NormalLeft
            || self.preconditioner_type != PreconditionerType::None
        {
            return Err(invalid(format!(
                "{name}.precision mixed: for CG on Normal_left without a preconditioner (CGNE)"
            )));
        }
        Ok(())
    }

    /// The Chebyshev preconditioner's settings (the defaults without a block).
    pub(crate) fn chebyshev_settings(&self) -> ChebyshevBlock {
        self.chebyshev.unwrap_or_default()
    }

    /// As a coarse solver: no operator, no preconditioner of its own (the inverses of the
    /// diagonal blocks are built in; further levels go into the MultiGrid block).
    pub(super) fn check_coarse(
        &self,
        name: &str,
        second: bool,
        normal: bool,
    ) -> Result<(), CliError> {
        if self.operator_type.is_some() {
            return Err(invalid(format!(
                "{name}: operator_type belongs to the outer solver only"
            )));
        }
        if self.precision.is_some() || self.convergence_criterion_squared_inner.is_some() {
            return Err(invalid(format!(
                "{name}: precision belongs to the outer solver; the coarse precision is MultiGrid.coarse_precision"
            )));
        }
        if self.preconditioner_type != PreconditionerType::None || self.chebyshev.is_some() {
            return Err(invalid(format!(
                "{name}: coarse solvers are preconditioned by the inverses of their diagonal blocks"
            )));
        }
        // The quark factor may be regularized as well (CG with tikhonov_epsilon).
        if self.tikhonov_epsilon != 0.0 && self.solver_type != SolverType::Cg {
            return Err(invalid(format!(
                "{name}: tikhonov_epsilon goes with solver_type CG in Coarse_Solver_PV"
            )));
        }
        match self.solver_type {
            SolverType::BiCgStab | SolverType::Gcr => Ok(()),
            SolverType::Cg if second && normal => Err(invalid(format!(
                "{name}: with operator_type Normal_left the second factor is P†D†P, not the Pauli-Villars factor the regularized solve is for; use BiCGStab or GCR"
            ))),
            SolverType::Cg if self.tikhonov_epsilon > 0.0 && self.tikhonov_epsilon.is_finite() =>
            {
                Ok(())
            }
            SolverType::Cg => Err(invalid(format!(
                "{name}: CG on the coarse lattice is the regularized solve of the Pauli-Villars factor; set a finite tikhonov_epsilon > 0 in Coarse_Solver_PV"
            ))),
            SolverType::Minres if second && !normal => Ok(()),
            SolverType::Minres if second => Err(invalid(format!(
                "{name}: with operator_type Normal_left the second factor is P†D†P, far from Γ5-Hermitian; use BiCGStab or GCR"
            ))),
            SolverType::Minres => Err(invalid(format!(
                "{name}: MINRES needs a Hermitian operator, which the quark factor is not"
            ))),
            other => Err(invalid(format!(
                "{name}: solver_type {other} is not available on the coarse lattice; use BiCGStab, GCR or MINRES"
            ))),
        }
    }

    /// How the coarse factor is solved (after `check_coarse`).
    pub(super) fn factor_solve(&self) -> FactorSolve {
        match self.solver_type {
            SolverType::Gcr => CoarseKrylov::Gcr {
                k: self.number_of_kept_directions,
            }
            .into(),
            SolverType::Minres => CoarseKrylov::Minres.into(),
            SolverType::Cg => FactorSolve::Regularized {
                eps: self.tikhonov_epsilon,
            },
            _ => CoarseKrylov::BiCgStab.into(),
        }
    }
}
