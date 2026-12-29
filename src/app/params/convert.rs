//! Reading a parameter file, checking it, and what it asks the program to run.

use super::blocks::MultigridBlock;
use super::*;
use crate::solver::preconditioner::multigrid::{BasisKind, CoarseLevels, MdwfMultigridSettings};

/// Whether a file is a parameter file in the style of Bridge++: one with a `Main` section.
pub(crate) fn is_bridge_style(path: &Path) -> Result<bool, CliError> {
    let text = std::fs::read_to_string(path).map_err(|e| CliError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    Ok(match path.extension().and_then(|e| e.to_str()) {
        Some("toml") => text
            .parse::<toml::Table>()
            .is_ok_and(|t| t.contains_key("Main")),
        _ => serde_yaml_ng::from_str::<serde_yaml_ng::Value>(&text)
            .ok()
            .and_then(|v| v.as_mapping().map(|m| m.contains_key("Main")))
            .unwrap_or(false),
    })
}

impl Params {
    /// The parameters written as YAML. A `MultiGrid_file` is not read: that needs the
    /// directory of the file (`load`).
    pub fn from_yaml(text: &str) -> Result<Self, CliError> {
        let params = serde_yaml_ng::from_str(text).map_err(|e| CliError::Parse(e.to_string()))?;
        Self::checked(params)
    }

    /// The parameters written as TOML; see `from_yaml`.
    pub fn from_toml(text: &str) -> Result<Self, CliError> {
        let params = toml::from_str(text).map_err(|e| CliError::Parse(e.to_string()))?;
        Self::checked(params)
    }

    fn checked(mut params: Self) -> Result<Self, CliError> {
        if params.multigrid.is_none() {
            if let Some(file) = &params.multigrid_file {
                return Err(invalid(format!(
                    "MultiGrid_file {file:?} is read relative to the parameter file: load the file itself"
                )));
            }
        }
        params.validate()?;
        Ok(params)
    }

    /// Read a parameter file; the format is chosen by the file extension.
    pub fn load(path: &Path) -> Result<Self, CliError> {
        let text = std::fs::read_to_string(path).map_err(|e| CliError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        let params: Self = match path.extension().and_then(|e| e.to_str()) {
            Some("toml") => toml::from_str(&text).map_err(|e| CliError::Parse(e.to_string()))?,
            Some("yaml" | "yml") => {
                serde_yaml_ng::from_str(&text).map_err(|e| CliError::Parse(e.to_string()))?
            }
            other => {
                return Err(invalid(format!(
                    "parameter file must end in .toml, .yaml or .yml, not {other:?}"
                )))
            }
        };
        let mut params = params;
        if let Some(file) = params.multigrid_file.clone() {
            if params.multigrid.is_some() {
                params.notes.push(format!(
                    "both a MultiGrid block and MultiGrid_file {file:?}; the block is used"
                ));
            } else {
                let file = path.parent().map_or(file.clone(), |d| d.join(&file));
                let text = std::fs::read_to_string(&file).map_err(|e| CliError::Io {
                    path: file.clone(),
                    source: e,
                })?;
                let block: MultigridFile = match file.extension().and_then(|e| e.to_str()) {
                    Some("toml") => {
                        toml::from_str(&text).map_err(|e| CliError::Parse(e.to_string()))?
                    }
                    _ => serde_yaml_ng::from_str(&text)
                        .map_err(|e| CliError::Parse(e.to_string()))?,
                };
                params.multigrid = Some(block.multigrid);
            }
        }
        params.validate()?;
        Ok(params)
    }

    /// What was given but is not used, worth a line in the output.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// Checks what the types cannot; what is only odd goes to the notes.
    pub(crate) fn validate(&mut self) -> Result<(), CliError> {
        let mut notes = std::mem::take(&mut self.notes);
        let result = self.check(&mut notes);
        self.notes = notes;
        result
    }

    fn check(&self, notes: &mut Vec<String>) -> Result<(), CliError> {
        if self.bridge_smear.is_some()
            || self.bridge_director_smear.is_some()
            || self.bridge_projection.is_some()
        {
            return Err(invalid(
                "Smear / Director_Smear / Projection: \"smear\" alone does not say what is smeared; gauge (link) smearing is the block GaugeSmearing (smear_type: Stout or APE, rho_uniform, number_of_smearing); the smearing of sources (operator smearing) is Source.source_type".into(),
            ));
        }
        self.check_common()?;
        if !self.fopr.fermion_type.is_domain_wall() {
            return self.check_wilson(notes);
        }
        Self::check_domain_wall_fopr(&self.fopr, "Fopr", notes)?;
        let m = &self.measure;
        if !m.momenta.is_empty() || m.proton || m.three_point.is_some() {
            return Err(invalid(
                "Measure.momenta, proton and three_point: for Wilson and clover fermions so far; domain-wall runs print the pion correlator and the residual mass".into(),
            ));
        }
        self.check_domain_wall(notes)
    }

    /// What a domain-wall quark needs of its `Fopr`.
    pub(crate) fn check_domain_wall_fopr(
        f: &FoprBlock,
        at: &str,
        notes: &mut Vec<String>,
    ) -> Result<(), CliError> {
        if f.gamma_matrix_type != GammaType::Dirac {
            return Err(invalid(format!(
                "{at}.gamma_matrix_type: only Dirac is implemented"
            )));
        }
        if let Some(b) = f.boundary_condition.iter().find(|b| b.abs() != 1) {
            return Err(invalid(format!(
                "{at}.boundary_condition: 1 (periodic) or -1 (antiperiodic), not {b}"
            )));
        }
        for (key, missing) in [
            ("quark_mass", f.quark_mass.is_none()),
            ("domain_wall_height", f.domain_wall_height.is_none()),
            (
                "extent_of_5th_dimension",
                f.extent_of_5th_dimension.is_none(),
            ),
        ] {
            if missing {
                return Err(invalid(format!(
                    "{at}.{key} is needed for domain-wall fermions"
                )));
            }
        }
        for (key, given) in [
            ("hopping_parameter", f.hopping_parameter.is_some()),
            ("clover_coefficient", f.clover_coefficient.is_some()),
        ] {
            if given {
                notes.push(format!(
                    "{at}.{key} is for Wilson and clover fermions; not used"
                ));
            }
        }
        Ok(())
    }

    /// The rest of a domain-wall file: the backend and the solver.
    fn check_domain_wall(&self, notes: &mut Vec<String>) -> Result<(), CliError> {
        match self.main.backend {
            Backend::Cpu => {}
            Backend::Simd => {
                let lanes = self.main.simd_lanes;
                if ![2, 4, 8].contains(&lanes) {
                    return Err(invalid(format!("Main.simd_lanes: 2, 4 or 8, not {lanes}")));
                }
                let cut = crate::Blocks::new(self.main.lattice_size, lanes);
                if cut.as_ref().and_then(|b| b.even_odd_index()).is_none() {
                    return Err(invalid(format!(
                        "Main.simd_lanes: the lattice {:?} cannot be cut into {lanes} sub-lattices whose lattice of blocks has even extents (needed for even-odd); use fewer lanes",
                        self.main.lattice_size
                    )));
                }
            }
            Backend::CudaBridge => {}
            Backend::Gpu => {
                return Err(invalid(
                    "Main.backend: gpu is not implemented yet; use cpu or cuda_bridge".into(),
                ))
            }
        }
        let s = &self.solver;
        s.check_preconditioner("Solver", self.multigrid.is_some(), notes)?;
        s.check_precision("Solver")?;
        let operator = s.operator();
        if matches!(operator, OperatorType::EvenOdd | OperatorType::Lexical) {
            return Err(invalid(format!(
                "Solver.operator_type {operator} is for Wilson and clover fermions; use PV_right, PV_left or Normal_left"
            )));
        }
        match (s.solver_type, operator) {
            (SolverType::Cg, OperatorType::PvRight | OperatorType::PvLeft) => {
                return Err(invalid(format!(
                    "Solver: CG needs a Hermitian positive operator; {operator} is not (use operator_type: Normal_left, which is CGNE)"
                )))
            }
            (SolverType::Minres, _) => {
                return Err(invalid(
                    "Solver: MINRES is for the second coarse factor only".into(),
                ))
            }
            (SolverType::Cg, _) if s.preconditioner_type == PreconditionerType::Multigrid => {
                return Err(invalid(
                    "Solver: the multigrid cycle is not a fixed symmetric map, which CG needs; use GCR on Normal_left".into(),
                ))
            }
            _ => {}
        }
        if let Some(mg) = self
            .multigrid
            .as_ref()
            .filter(|_| s.preconditioner_type == PreconditionerType::Multigrid)
        {
            if mg.setup.bootstrap_maximum_number_of_rounds.is_some()
                && (s.solver_type != SolverType::Gcr || s.mixed().is_some())
            {
                return Err(invalid(format!(
                    "MultiGrid.Setup.bootstrap_maximum_number_of_rounds: rounds are added where GCR stalls; Solver is {}",
                    s.solver_type
                )));
            }
            let normal = operator == OperatorType::NormalLeft;
            mg.check_domain_wall("MultiGrid", self.main.lattice_size, normal)?;
            mg.check_coarse_precision("MultiGrid", self.main.backend)?;
        }
        Ok(())
    }

    /// What every fermion needs: the gamma matrices, the boundary, the source.
    fn check_common(&self) -> Result<(), CliError> {
        if self.fopr.gamma_matrix_type != GammaType::Dirac {
            return Err(invalid(
                "Fopr.gamma_matrix_type: only Dirac is implemented".into(),
            ));
        }
        let domain_wall = self.fopr.fermion_type.is_domain_wall();
        if let Some(b) = self
            .fopr
            .boundary_condition
            .iter()
            .find(|b| b.abs() > 1 || (domain_wall && **b == 0))
        {
            return Err(invalid(format!(
                "Fopr.boundary_condition: 1 (periodic) or -1 (antiperiodic){}, not {b}",
                if domain_wall { "" } else { " or 0 (Dirichlet)" }
            )));
        }
        if domain_wall {
            if self.quark_2.is_some() || self.quark_3.is_some() || self.quark_4.is_some() {
                return Err(invalid(
                    "Quark_2 … Quark_4 are for Wilson and clover runs; a domain-wall run has one quark".into(),
                ));
            }
            if self.gauge_fixing.is_some() {
                return Err(invalid("GaugeFixing is for Wilson and clover runs".into()));
            }
            if self
                .source
                .is_some_and(|s| s.source_type != SourceType::Local)
            {
                return Err(invalid(
                    "Source.source_type: domain-wall runs take a Local source".into(),
                ));
            }
        }
        if self.main.backend == Backend::Gpu {
            return Err(invalid(
                "Main.backend: gpu is not implemented yet; use cpu or cuda_bridge".into(),
            ));
        }
        if self.main.backend == Backend::CudaBridge {
            self.check_cuda_bridge()?;
        }
        if let Some(src) = &self.source {
            self.check_source(src, "Source")?;
        }
        Ok(())
    }

    /// What `backend : cuda_bridge` can do so far.
    fn check_cuda_bridge(&self) -> Result<(), CliError> {
        let dwf = self.fopr.fermion_type == FermionType::DomainWall;
        self.main.check_cuda_bridge(dwf)?;
        let grid = self.main.grid_size;
        if dwf
            && grid != [1; NDim]
            && self.solver.preconditioner_type == PreconditionerType::Multigrid
        {
            if let Some(mg) = &self.multigrid {
                let local = core::array::from_fn(|mu| self.main.lattice_size[mu] / grid[mu].max(1));
                if let Some(why) = mg
                    .mdwf_settings(PrecisionType::Single)
                    .refused_on_several(local)
                {
                    return Err(invalid(format!("Main.grid_size {grid:?}: {why}")));
                }
            }
        }
        if self.solver.preconditioner_type == PreconditionerType::Multigrid && !dwf {
            if let Some(mg) = &self.multigrid {
                if let Some(why) = mg.wilson().refused_on_the_device() {
                    return Err(invalid(format!("Main.backend cuda_bridge: {why}")));
                }
            }
        }
        Ok(())
    }

    /// A source: inside the lattice, with what its type needs.
    fn check_source(&self, src: &SourceBlock, name: &str) -> Result<(), CliError> {
        let n = src.number_of_rhs_per_solve;
        if !(1..=12).contains(&n) {
            return Err(invalid(format!(
                "{name}.number_of_rhs_per_solve: 1 to 12, not {n}"
            )));
        }
        if src
            .source_position
            .iter()
            .zip(&self.main.lattice_size)
            .any(|(x, l)| x >= l)
        {
            return Err(invalid(format!(
                "{name}.source_position {:?} is outside the lattice {:?}",
                src.source_position, self.main.lattice_size
            )));
        }
        if src.source_type == SourceType::Exponential
            && (src.slope.is_none() || src.power.is_none())
        {
            return Err(invalid(format!(
                "{name}: an Exponential source needs slope and power (exp(-slope r^power))"
            )));
        }
        Ok(())
    }

    /// What a Wilson or clover quark needs of its `Fopr`.
    pub(crate) fn check_wilson_fopr(
        f: &FoprBlock,
        at: &str,
        notes: &mut Vec<String>,
    ) -> Result<(), CliError> {
        let name = f.fermion_type;
        if name.is_domain_wall() {
            return Err(invalid(format!(
                "{at}.fermion_type: the quarks of one run are Wilson or clover fermions, not {name}"
            )));
        }
        if f.gamma_matrix_type != GammaType::Dirac {
            return Err(invalid(format!(
                "{at}.gamma_matrix_type: only Dirac is implemented"
            )));
        }
        if let Some(b) = f.boundary_condition.iter().find(|b| b.abs() > 1) {
            return Err(invalid(format!(
                "{at}.boundary_condition: 1 (periodic), -1 (antiperiodic) or 0 (Dirichlet), not {b}"
            )));
        }
        if f.hopping_parameter.is_none() {
            return Err(invalid(format!(
                "{at}.hopping_parameter is needed for {name} fermions"
            )));
        }
        match (name, f.clover_coefficient.is_some()) {
            (FermionType::Clover, false) => {
                return Err(invalid(format!(
                    "{at}.clover_coefficient is needed for clover fermions"
                )))
            }
            (FermionType::Wilson, true) => notes.push(format!(
                "{at}.clover_coefficient is not used by Wilson fermions (fermion_type: Clover uses it)"
            )),
            _ => {}
        }
        for (key, given) in [
            ("quark_mass", f.quark_mass.is_some()),
            ("domain_wall_height", f.domain_wall_height.is_some()),
            (
                "extent_of_5th_dimension",
                f.extent_of_5th_dimension.is_some(),
            ),
            ("neff_alpha", f.neff_alpha != 1.0),
        ] {
            if given {
                notes.push(format!("{at}.{key} is for domain-wall fermions; not used"));
            }
        }
        Ok(())
    }

    /// Wilson and clover fermions: what the program of `ruttice::app::run` needs, which
    /// is then checked again there (lattice, blocks, SIMD widths, processes).
    fn check_wilson(&self, notes: &mut Vec<String>) -> Result<(), CliError> {
        let name = self.fopr.fermion_type;
        Self::check_wilson_fopr(&self.fopr, "Fopr", notes)?;
        if (self.quark_3.is_some() && self.quark_2.is_none())
            || (self.quark_4.is_some() && self.quark_3.is_none())
        {
            return Err(invalid(
                "Quark_3 needs Quark_2, and Quark_4 needs Quark_3".into(),
            ));
        }
        for (k, q) in self.more_quarks().into_iter().enumerate() {
            let at = format!("Quark_{}", k + 2);
            Self::check_wilson_fopr(&q.fopr, &format!("{at}.Fopr"), notes)?;
            self.check_source(&q.source, &format!("{at}.Source"))?;
        }
        if self.source.is_none() {
            return Err(invalid(format!(
                "Source: {name} runs solve for the propagator of a source; add a Source block"
            )));
        }
        let s = &self.solver;
        s.check_preconditioner("Solver", self.multigrid.is_some(), notes)?;
        if s.precision == Some(SolverPrecision::Mixed) {
            return Err(invalid(format!(
                "Solver.precision mixed: for domain-wall fermions so far, not {name}"
            )));
        }
        match s.solver_type {
            SolverType::Cg | SolverType::BiCgStab | SolverType::Fgmres => {}
            other => {
                return Err(invalid(format!(
                    "Solver: {other} is not available for {name} fermions; use CG (on the normal equations), BiCGStab or FGMRES"
                )))
            }
        }
        if let Some(o) = s
            .operator_type
            .filter(|o| !matches!(o, OperatorType::EvenOdd | OperatorType::Lexical))
        {
            return Err(invalid(format!(
                "Solver.operator_type {o} is for domain-wall fermions; use Even_odd or Lexical"
            )));
        }
        match s.preconditioner_type {
            PreconditionerType::Chebyshev => {
                return Err(invalid(format!(
                    "Solver: the Chebyshev preconditioner is for domain-wall fermions; use MG or None for {name}"
                )))
            }
            PreconditionerType::Multigrid if s.solver_type == SolverType::Cg => {
                return Err(invalid(
                    "Solver: the multigrid needs a flexible solver: BiCGStab or FGMRES".into(),
                ))
            }
            _ => {}
        }
        if let Some(mg) = self
            .multigrid
            .as_ref()
            .filter(|_| s.preconditioner_type == PreconditionerType::Multigrid)
        {
            mg.check_wilson("MultiGrid", name, self.main.lattice_size, notes)?;
        }
        Ok(())
    }

    /// Wilson and clover fermions: the parameter file of `ruttice::app::run` this one
    /// describes (the propagator of the source, all meson channels).
    pub fn to_config(&self) -> Config {
        let quark = |f: &FoprBlock, src: &SourceBlock| {
            let boundary = f.boundary_config();
            let kappa = f.hopping_parameter.expect("checked");
            let position = src.source_position;
            QuarkConfig {
                fermion: match f.fermion_type {
                    FermionType::Wilson => FermionConfig::Wilson { kappa, boundary },
                    FermionType::Clover => FermionConfig::Clover {
                        kappa,
                        csw: f.clover_coefficient.expect("checked"),
                        boundary,
                    },
                    FermionType::DomainWall => {
                        unreachable!("domain-wall runs do not go through Config")
                    }
                },
                source: match src.source_type {
                    SourceType::Local => SourceConfig::Point { position },
                    SourceType::Exponential => SourceConfig::Exponential {
                        position,
                        slope: src.slope.expect("checked"),
                        power: src.power.expect("checked"),
                    },
                },
            }
        };
        let s = &self.solver;
        let multigrid = self
            .multigrid
            .as_ref()
            .filter(|_| s.preconditioner_type == PreconditionerType::Multigrid)
            .map(MultigridBlock::wilson);
        let first = quark(&self.fopr, self.source.as_ref().expect("checked"));
        let more = self
            .more_quarks()
            .into_iter()
            .map(|q| quark(&q.fopr, &q.source));
        Config {
            lattice: self.main.lattice_size,
            process_grid: (self.main.grid_size != [1; NDim]).then_some(self.main.grid_size),
            gauge: GaugeConfig {
                file: self.gauge.config_filename_input.clone(),
                format: GaugeFormat::from(self.gauge.gauge_config_type_input),
                fixing: self.gauge_fixing.map(|g| g.to_config()),
            },
            gauge_smearing: self.gauge_smearing.map(|g| g.to_config()),
            solver: SolverConfig {
                kind: match s.solver_type {
                    SolverType::Cg => SolverKind::CgNormal,
                    SolverType::BiCgStab => SolverKind::Bicgstab,
                    _ => SolverKind::Fgmres,
                },
                even_odd: s.operator_type != Some(OperatorType::Lexical),
                tolerance_squared: s.convergence_criterion_squared,
                // FGMRES keeps its Krylov space of number_of_kept_directions vectors and
                // restarts until maximum_number_of_iteration iterations are done.
                max_iterations: if s.solver_type == SolverType::Fgmres {
                    s.number_of_kept_directions
                } else {
                    s.maximum_number_of_iteration
                },
                max_restarts: if s.solver_type == SolverType::Fgmres {
                    (s.maximum_number_of_iteration / s.number_of_kept_directions.max(1)).max(1)
                } else {
                    s.maximum_number_of_restart.max(1)
                },
                simd: match self.main.backend {
                    Backend::Simd => self.main.simd_lanes,
                    _ => 1,
                },
                cuda_bridge: self.main.backend == Backend::CudaBridge,
                multigrid,
            },
            quark: std::iter::once(first).chain(more).collect(),
            measure: self.measure.clone(),
            output: self.output.clone(),
        }
    }

    /// The quarks after the first (`Quark_2` …), in order.
    pub(crate) fn more_quarks(&self) -> Vec<&QuarkBlock> {
        [&self.quark_2, &self.quark_3, &self.quark_4]
            .into_iter()
            .map_while(|q| q.as_ref())
            .collect()
    }

    /// The domain-wall operator of `Fopr` (α = 1; set α with `Mdwf::set_alpha`).
    pub(crate) fn mdwf_params(&self, mass: f64) -> MdwfParams {
        self.fopr.mdwf(mass)
    }

    /// The operator the outer solver works on: by default `Normal_left` for CG and
    /// `PV_right` otherwise for domain-wall fermions, `Even_odd` for Wilson and clover.
    pub fn operator(&self) -> OperatorType {
        if self.fopr.fermion_type.is_domain_wall() {
            self.solver.operator()
        } else {
            self.solver.operator_type.unwrap_or(OperatorType::EvenOdd)
        }
    }

    /// The even-odd form of the domain-wall operator, and whether D_PV is replaced by D
    /// (CGNE).
    pub fn form(&self) -> (EoForm, bool) {
        match self.solver.operator() {
            OperatorType::PvRight => (EoForm::Right, false),
            OperatorType::PvLeft => (EoForm::Left, false),
            OperatorType::NormalLeft => (EoForm::Left, true),
            other => unreachable!("{other} was refused for domain-wall fermions"),
        }
    }

    /// The settings of the multigrid cycle, setup and bootstrap, when it is the
    /// preconditioner.
    pub fn multigrid(&self) -> Option<(PvEoParams, LowModeParams, BootstrapParams)> {
        if self.solver.preconditioner_type != PreconditionerType::Multigrid {
            return None;
        }
        self.multigrid.as_ref().map(MultigridBlock::domain_wall)
    }
}

impl MultigridBlock {
    /// The cycle, the filter and the bootstrap of the domain-wall multigrid of this block.
    pub(crate) fn domain_wall(&self) -> (PvEoParams, LowModeParams, BootstrapParams) {
        let level = &self.level1;
        let (coarse_d, coarse_pv) = (level.solver_d(true), level.solver_pv());
        let cycle = PvEoParams {
            chebyshev_steps: self.smoother.number_of_steps.unwrap_or(cheb_steps()),
            chebyshev_ratio: self.smoother.interval_ratio,
            coarse_tolerance_sqr: coarse_d.convergence_criterion_squared,
            coarse_max_iterations: coarse_d.maximum_number_of_iteration,
            pv_tolerance_sqr: coarse_pv.convergence_criterion_squared,
            pv_max_iterations: coarse_pv.maximum_number_of_iteration,
            d_solver: coarse_d.factor_solve(),
            pv_solver: coarse_pv.factor_solve(),
            coarse_matrices_half: self.coarse_precision() == CoarsePrecision::Half,
            least_squares: LeastSquaresParams {
                directions: self.least_squares.number_of_directions,
                rounds: self.least_squares.number_of_rounds,
                tolerance_sqr: self.least_squares.convergence_criterion_squared,
                minimum_ratio: self.least_squares.minimum_ratio,
                minimum_image: self.least_squares.minimum_image,
            },
            ..PvEoParams::default()
        };
        let low = LowModeParams {
            vectors: self.setup.filter_number_of_vectors,
            rounds: self.setup.filter_number_of_rounds,
            chunk: self.setup.filter_number_in_block,
            seed: self.setup.seed,
        };
        let (rounds, probe_tolerance_sqr) = self.setup.domain_wall_rounds();
        // With the rule (`probe_tolerance_sqr`) the setup's rounds end on it, at their limit or at the
        // maximum the solves may add up to.
        let rounds = match (
            probe_tolerance_sqr,
            self.setup.bootstrap_maximum_number_of_rounds,
        ) {
            (Some(_), Some(max)) => rounds.min(max),
            _ => rounds,
        };
        let coarse = self.setup.bootstrap_coarse_convergence_criterion_squared;
        let boot = BootstrapParams {
            rounds,
            probe_tolerance_sqr,
            min_rounds: BootstrapParams::automatic().min_rounds,
            first_round: 0,
            max_rounds: self.setup.bootstrap_maximum_number_of_rounds,
            steps: self.setup.bootstrap_number_of_steps,
            cycle: PvEoParams {
                least_squares: LeastSquaresParams::default(),
                coarse_tolerance_sqr: coarse.unwrap_or(cycle.coarse_tolerance_sqr),
                pv_tolerance_sqr: coarse.unwrap_or(cycle.pv_tolerance_sqr),
                ..cycle
            },
        };
        (cycle, low, boot)
    }

    /// What the block asks of the domain-wall multigrid, the same for the propagator runs and
    /// HMC; the cycle above the coarse lattice in `fine_default` unless `fine_precision` says
    /// (single for both).
    pub(crate) fn mdwf_settings(&self, fine_default: PrecisionType) -> MdwfMultigridSettings {
        let (cycle, low_modes, bootstrap) = self.domain_wall();
        MdwfMultigridSettings {
            block: self.level1.block_size,
            test_vectors: self.level1.test_vectors(true) / 2,
            low_modes,
            bootstrap,
            cycle,
            coarse_double: self.coarse_precision() == CoarsePrecision::Double,
            fine_single: self.fine_precision_given.unwrap_or(fine_default) == PrecisionType::Single,
            basis_single: self.basis_precision() == BasisPrecision::Single,
            basis: match self.basis() {
                BasisChoice::Shared => BasisKind::Shared,
                BasisChoice::Split => BasisKind::Split,
            },
            levels: CoarseLevels::new(
                &self.super_blocks(),
                &self.level_bootstrap(),
                self.levels_for_pauli_villars,
            ),
        }
    }

    /// The multigrid of Wilson and clover fermions of this block.
    pub fn wilson(&self) -> MultigridConfig {
        let (l, sm) = (&self.level1, &self.smoother);
        let coarse = l.solver_d(false);
        let gmres = sm.smoother_type == Some(SmootherType::Gmres);
        MultigridConfig {
            block: l.block_size,
            test_vectors: l.test_vectors(false),
            setup_iterations: self.setup.rounds(),
            coarse_solver: match coarse.solver_type {
                SolverType::Fgmres => CoarseSolverKind::Gmres,
                _ => CoarseSolverKind::Bicgstab,
            },
            coarse_tolerance_squared: coarse.convergence_criterion_squared,
            coarse_max_iterations: coarse.maximum_number_of_iteration,
            precondition_coarse_diagonal: l.precondition_diagonal,
            smoother: if gmres {
                SmootherKind::Gmres
            } else {
                SmootherKind::Sap
            },
            pre_smoothing: sm.pre_smoothing,
            smoother_cycles: sm.number_of_cycles.unwrap_or(4),
            smoother_block_steps: sm.number_of_steps.unwrap_or(6),
            smoother_iterations: sm.number_of_steps.unwrap_or(4),
            smoother_tolerance_squared: sm.convergence_criterion_squared.unwrap_or(1e-3),
            precision: match self.coarse_precision() {
                CoarsePrecision::Double => Precision::Double,
                // `check_wilson` refuses half.
                CoarsePrecision::Single | CoarsePrecision::Half => Precision::Single,
            },
            seed: self.setup.seed,
            level2_super_block: self.level2.map(|l| l.super_block_size),
            level3_super_block: self.level3.map(|l| l.super_block_size),
        }
    }

    /// The block divides `lattice` and each level below the coarse lattice the one above.
    fn check_levels(&self, at: &str, lattice: [usize; NDim]) -> Result<(), CliError> {
        let block = self.level1.block_size;
        if (0..NDim).any(|mu| block[mu] == 0 || !lattice[mu].is_multiple_of(block[mu])) {
            return Err(invalid(format!(
                "{at}.MultiGrid_Level1.block_size {block:?} must divide the lattice {lattice:?}"
            )));
        }
        let given = [&self.level2, &self.level3, &self.level4]
            .iter()
            .filter(|l| l.is_some())
            .count();
        let levels = self.super_blocks();
        if given != levels.len() {
            return Err(invalid(format!(
                "{at}: MultiGrid_Level3 needs MultiGrid_Level2, and MultiGrid_Level4 needs MultiGrid_Level3"
            )));
        }
        let mut ext: Vec<usize> = (0..NDim).map(|mu| lattice[mu] / block[mu]).collect();
        for (k, &sb) in levels.iter().enumerate() {
            if sb == 0 || ext.iter().any(|e| e % sb != 0) {
                return Err(invalid(format!(
                    "{at}.MultiGrid_Level{}: super_block_size {sb} does not divide the extent {ext:?} of level {}",
                    k + 2,
                    k + 1
                )));
            }
            ext.iter_mut().for_each(|e| *e /= sb);
        }
        Ok(())
    }

    /// Refuses coarse matrices in half precision on the CPU, which has none.
    pub(crate) fn check_coarse_precision(
        &self,
        at: &str,
        backend: Backend,
    ) -> Result<(), CliError> {
        if self.coarse_precision() == CoarsePrecision::Half && backend != Backend::CudaBridge {
            return Err(invalid(format!(
                "{at}.coarse_precision : half needs Main.backend : cuda_bridge; use single or double on the CPU"
            )));
        }
        Ok(())
    }

    /// The block as the multigrid of domain-wall fermions on `lattice` takes it, the block
    /// being called `at` in messages; `normal`: for the normal equations (CGNE).
    pub(crate) fn check_domain_wall(
        &self,
        at: &str,
        lattice: [usize; NDim],
        normal: bool,
    ) -> Result<(), CliError> {
        if let Some(key) = self.unused_by_domain_wall().first() {
            return Err(invalid(format!(
                "{at}.{key} is for Wilson and clover fermions; domain-wall fermions do not use it"
            )));
        }
        let level = &self.level1;
        if let Some(t) = self
            .smoother
            .smoother_type
            .filter(|t| *t != SmootherType::Chebyshev)
        {
            return Err(invalid(format!(
                "{at}.Smoother: {t} is for Wilson and clover fermions; the domain-wall smoother is Chebyshev"
            )));
        }
        level.solver_d(true).check_coarse(
            &format!("{at}.MultiGrid_Level1.Coarse_Solver_D"),
            false,
            normal,
        )?;
        level.solver_pv().check_coarse(
            &format!("{at}.MultiGrid_Level1.Coarse_Solver_PV"),
            true,
            normal,
        )?;
        if self.levels_for_pauli_villars && level.solver_pv().solver_type != SolverType::Minres {
            return Err(invalid(format!(
                "{at}.levels_for_pauli_villars: the levels of the Pauli-Villars factor go with MultiGrid_Level1.Coarse_Solver_PV solver_type MINRES (the default is CG on the regularized normal equations, which takes none)"
            )));
        }
        let least = &self.least_squares;
        if least.number_of_directions > 0 {
            if self.basis() == BasisChoice::Split {
                return Err(invalid(format!(
                    "{at}.Least_Squares is for basis : Shared; remove it or use the shared basis"
                )));
            }
            if normal || level.solver_d(true).factor_solve().regularized().is_some() {
                return Err(invalid(format!(
                    "{at}.Least_Squares needs a Krylov solver for the quark factor and the Pauli-Villars operator; remove it, or remove tikhonov_epsilon of MultiGrid_Level1.Coarse_Solver_D and Normal_left"
                )));
            }
            let tolerance = least.convergence_criterion_squared;
            if least.number_of_rounds == 0 || !(tolerance > 0.0 && tolerance < 1.0) {
                return Err(invalid(format!(
                    "{at}.Least_Squares: number_of_rounds must be at least 1 and convergence_criterion_squared between 0 and 1"
                )));
            }
        }
        self.setup.rounds_auto(at)?;
        if self.setup.bootstrap_minimum_gain.is_some() {
            return Err(invalid(format!(
                "{at}.Setup.bootstrap_minimum_gain is gone: a small gain also came from a cycle still too weak, and the rounds ended too early; remove it, or write bootstrap_convergence_criterion_squared, the |r|²/|b|² to which the cycle must solve the lowest Ritz vector (0.03 by default)"
            )));
        }
        if let Some(c) = self.setup.bootstrap_coarse_convergence_criterion_squared {
            if !(c > 0.0 && c < 1.0) {
                return Err(invalid(format!(
                    "{at}.Setup.bootstrap_coarse_convergence_criterion_squared must be between 0 and 1"
                )));
            }
        }
        let criterion = self.setup.bootstrap_convergence_criterion_squared;
        if criterion.is_some_and(|c| !(c > 0.0 && c < 1.0)) {
            return Err(invalid(format!(
                "{at}.Setup.bootstrap_convergence_criterion_squared must be between 0 and 1: it is the |r|²/|b|² to which the cycle must solve the lowest Ritz vector for the rounds of the bootstrap to end (0.03 by default)"
            )));
        }
        if let (Some(rounds), Some(_)) = (self.setup.number_of_rounds(), criterion) {
            return Err(invalid(format!(
                "{at}.Setup.bootstrap_convergence_criterion_squared has no use with bootstrap_number_of_rounds : {rounds}, which does exactly that many rounds; write bootstrap_number_of_rounds : auto to end the rounds on it, or remove it"
            )));
        }
        if let Some(max) = self.setup.bootstrap_maximum_number_of_rounds {
            // Rounds the setup may do: the number given, or with the rule (auto)
            // at least the rounds it does without a probe.
            let (least, what) = match self.setup.domain_wall_rounds() {
                (rounds, None) => (rounds, "bootstrap_number_of_rounds"),
                (_, Some(_)) => (
                    BootstrapParams::automatic().min_rounds,
                    "the rounds of the automatic rule before its probe",
                ),
            };
            if max < least {
                return Err(invalid(format!(
                    "{at}.Setup.bootstrap_maximum_number_of_rounds : {max} is below {what} ({least}); it counts all the rounds, those of the setup included"
                )));
            }
        }
        let n = level.test_vectors(true);
        if !n.is_multiple_of(2) || n / 2 > self.setup.filter_number_of_vectors {
            return Err(invalid(format!(
                "{at}.MultiGrid_Level1: number_of_test_vectors must be even and at most twice Setup.filter_number_of_vectors"
            )));
        }
        // A coarse site has n components with a split basis and 2 n with a shared one, on every level.
        // The kernels read matrices in half precision four columns at a time.
        if self.coarse_precision() == CoarsePrecision::Half
            && self.basis() == BasisChoice::Split
            && !n.is_multiple_of(4)
        {
            return Err(invalid(format!(
                "{at}.MultiGrid_Level1.number_of_test_vectors : {n} must be a multiple of 4 with coarse_precision : half and basis : Split; change it or use coarse_precision : single"
            )));
        }
        self.check_levels(at, lattice)
    }

    /// The block as the multigrid of Wilson and clover fermions (`name`) on `lattice` takes it;
    /// what it does not use goes into `notes`.
    pub(crate) fn check_wilson(
        &self,
        at: &str,
        name: FermionType,
        lattice: [usize; NDim],
        notes: &mut Vec<String>,
    ) -> Result<(), CliError> {
        if self.coarse_precision() == CoarsePrecision::Half {
            return Err(invalid(format!(
                "{at}.coarse_precision : half is for domain-wall fermions on the device so far; use single or double for {name}"
            )));
        }
        if self.smoother.smoother_type == Some(SmootherType::Chebyshev) {
            return Err(invalid(format!(
                "{at}.Smoother: Chebyshev is the domain-wall smoother; use SAP or GMRES for {name}"
            )));
        }
        match self.level1.solver_d(false).solver_type {
            SolverType::BiCgStab | SolverType::Fgmres => {}
            other => {
                return Err(invalid(format!(
                    "{at}.MultiGrid_Level1.Coarse_Solver_D: {other} is not available for {name}; use BiCGStab or GMRES"
                )))
            }
        }
        if self.level4.is_some() {
            return Err(invalid(format!(
                "{at}.MultiGrid_Level4: {name} fermions take levels down to MultiGrid_Level3"
            )));
        }
        for (key, given) in [
            (
                "MultiGrid_Level1.Coarse_Solver_PV",
                self.level1.coarse_pv.is_some(),
            ),
            ("fine_precision", self.fine_precision_given.is_some()),
            ("basis_precision", self.basis_precision_given.is_some()),
            ("basis", self.basis_given.is_some()),
            ("levels_for_pauli_villars", self.levels_for_pauli_villars),
            ("Setup.checkpoint", self.setup.checkpoint.is_some()),
            (
                "Setup.bootstrap_minimum_gain",
                self.setup.bootstrap_minimum_gain.is_some(),
            ),
            (
                "Setup.bootstrap_convergence_criterion_squared",
                self.setup.bootstrap_convergence_criterion_squared.is_some(),
            ),
            (
                "Setup.bootstrap_maximum_number_of_rounds",
                self.setup.bootstrap_maximum_number_of_rounds.is_some(),
            ),
            (
                "Setup.bootstrap_number_of_rounds : auto",
                self.setup.rounds_auto(at)?,
            ),
        ] {
            if given {
                notes.push(format!(
                    "{at}.{key} is for domain-wall fermions; not used for {name}"
                ));
            }
        }
        for key in self.unused_by_wilson() {
            notes.push(format!(
                "{at}.{key} is for domain-wall fermions; not used for {name}"
            ));
        }
        self.check_levels(at, lattice)
    }
}
