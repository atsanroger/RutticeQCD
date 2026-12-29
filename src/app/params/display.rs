//! What will run, in a few lines.

use super::super::log::{block, item};
use super::*;
use std::io::Write;

/// "f32" or "f64".
fn bits(precision: PrecisionType) -> &'static str {
    match precision {
        PrecisionType::Single => "f32",
        PrecisionType::Double => "f64",
    }
}

/// The precision of the coarse operators and solves.
fn coarse_bits(precision: CoarsePrecision) -> &'static str {
    match precision {
        CoarsePrecision::Half => "f32 (matrices f16)",
        CoarsePrecision::Single => "f32",
        CoarsePrecision::Double => "f64",
    }
}

/// A coarse solver and what ends it.
fn coarse_solver(s: &SolverBlock) -> String {
    let shift = match s.tikhonov_epsilon {
        0.0 => String::new(),
        eps => format!(" + Tikhonov (eps = {eps:e})"),
    };
    format!(
        "{}{shift} (|r|^2/|b|^2 < {:e}, max_iter = {})",
        s.solver_type, s.convergence_criterion_squared, s.maximum_number_of_iteration
    )
}

/// The blocks of a domain-wall run in the log, the defaults filled in.
impl Params {
    pub(crate) fn write_main(
        &self,
        out: &mut dyn Write,
        file: &std::path::Path,
        grid: [usize; NDim],
    ) -> std::io::Result<()> {
        block(out, "Main")?;
        item(out, "Input", file.display())?;
        item(out, "Lattice", format_args!("{:?}", self.main.lattice_size))?;
        let ranks: usize = grid.iter().product();
        let s = if ranks == 1 { "" } else { "s" };
        item(out, "Grid", format_args!("{ranks} rank{s} {grid:?}"))?;
        if self.main.backend == Backend::Simd {
            item(out, "SIMD", format_args!("{} lanes", self.main.simd_lanes))?;
        }
        Ok(())
    }

    /// The blocks after that of the links: the operator, the solver, the multigrid, the source.
    pub(crate) fn write_domain_wall(&self, out: &mut dyn Write) -> std::io::Result<()> {
        let (fo, s) = (&self.fopr, &self.solver);
        let operator = self.operator();
        let shown = |x: Option<f64>| x.map_or("?".to_string(), |x| x.to_string());
        block(out, "FermionOperator")?;
        item(
            out,
            "Type",
            format_args!("{} (even-odd, {operator})", fo.fermion_type),
        )?;
        let mut params = format!(
            "Ls = {}, M5 = {}, b = {}, c = {}, alpha = {}",
            fo.ls(),
            shown(fo.domain_wall_height),
            fo.coefficient_b,
            fo.coefficient_c,
            fo.neff_alpha
        );
        if fo.neff_alpha_pauli_villars != 1.0 {
            params += &format!(", alpha_PV = {}", fo.neff_alpha_pauli_villars);
        }
        item(out, "Params", params)?;
        item(
            out,
            "Mass",
            format_args!(
                "m_q = {}, m_PV = {}",
                fo.mass(),
                fo.quark_mass_pauli_villars
            ),
        )?;
        item(out, "BC", format_args!("{:?}", fo.boundary_condition))?;

        block(out, "Solver")?;
        let kept = match s.solver_type {
            SolverType::Gcr | SolverType::Fgmres => format!("({})", s.number_of_kept_directions),
            _ => String::new(),
        };
        let precision = match s.mixed() {
            Some(drop) => format!(
                "mixed precision: f64 outer / f32 inner, reliable update at each fall of |r|^2 by {drop:e}"
            ),
            None => "f64".to_string(),
        };
        item(
            out,
            "Outer",
            format_args!("{}{kept} on {operator} ({precision})", s.solver_type),
        )?;
        item(
            out,
            "Stopping",
            format_args!(
                "|Dx-b|^2/|b|^2 < {:e} (max_iter = {})",
                s.convergence_criterion_squared, s.maximum_number_of_iteration
            ),
        )?;
        let multigrid = self
            .multigrid
            .as_ref()
            .filter(|_| self.multigrid().is_some());
        let precond = match (s.preconditioner_type, multigrid) {
            (PreconditionerType::Multigrid, Some(mg)) => {
                format!("MultiGrid ({}-level)", 2 + mg.super_blocks().len())
            }
            (PreconditionerType::Chebyshev, _) => {
                let c = s.chebyshev_settings();
                format!(
                    "Chebyshev ({} steps, [hi/{}, hi])",
                    c.number_of_steps, c.interval_ratio
                )
            }
            _ => "none".to_string(),
        };
        item(out, "Precond", precond)?;
        if let Some(mg) = multigrid {
            self.write_multigrid(out, mg)?;
        }

        block(out, "Source")?;
        match &self.source {
            None => item(out, "Type", "random vectors")?,
            Some(src) => {
                item(
                    out,
                    "Type",
                    format_args!(
                        "{} at {:?} (12 columns, {} per solve)",
                        src.source_type, src.source_position, src.number_of_rhs_per_solve
                    ),
                )?;
                item(out, "Measure", "meson correlators, residual mass (m_res)")?;
            }
        }
        for note in &self.notes {
            item(out, "Note", note)?;
        }
        Ok(())
    }

    /// The blocks after that of the links for Wilson and clover fermions: the quarks, the solver,
    /// the multigrid, the measurements.
    pub(crate) fn write_wilson(&self, out: &mut dyn Write) -> std::io::Result<()> {
        let (s, operator) = (&self.solver, self.operator());
        let quark = |out: &mut dyn Write, k: usize, fo: &FoprBlock, src: Option<&SourceBlock>| {
            let shown = |x: Option<f64>| x.map_or("?".to_string(), |x| x.to_string());
            let csw = fo.clover_coefficient;
            item(
                out,
                &format!("Quark {k}"),
                format_args!(
                    "{}, kappa = {}{} | BC {:?}",
                    fo.fermion_type,
                    shown(fo.hopping_parameter),
                    csw.filter(|_| fo.fermion_type == FermionType::Clover)
                        .map_or(String::new(), |c| format!(", c_SW = {c}")),
                    fo.boundary_condition
                ),
            )?;
            match src {
                None => Ok(()),
                Some(src) => item(
                    out,
                    "  Source",
                    format_args!("{} at {:?}", src.source_type, src.source_position),
                ),
            }
        };
        block(out, "FermionOperator")?;
        quark(out, 1, &self.fopr, self.source.as_ref())?;
        for (k, q) in self.more_quarks().into_iter().enumerate() {
            quark(out, k + 2, &q.fopr, Some(&q.source))?;
        }

        block(out, "Solver")?;
        let normal = match s.solver_type {
            SolverType::Cg => " on the normal equations (CGNE)",
            _ => "",
        };
        item(
            out,
            "Outer",
            format_args!("{}{normal}, {operator} (f64)", s.solver_type),
        )?;
        item(
            out,
            "Stopping",
            format_args!(
                "|r|^2/|b|^2 < {:e} (max_iter = {}, max_restart = {})",
                s.convergence_criterion_squared,
                s.maximum_number_of_iteration,
                s.maximum_number_of_restart
            ),
        )?;
        let multigrid = self
            .multigrid
            .as_ref()
            .filter(|_| s.preconditioner_type == PreconditionerType::Multigrid);
        item(
            out,
            "Precond",
            multigrid.map_or("none", |_| "MultiGrid (2-level)"),
        )?;
        if let Some(mg) = multigrid {
            let (l, sm) = (&mg.level1, &mg.smoother);
            block(out, "MultiGrid")?;
            item(out, "Block", format_args!("{:?}", l.block_size))?;
            item(
                out,
                "Basis",
                format_args!("{} test vectors", l.test_vectors(false)),
            )?;
            item(
                out,
                "Setup",
                format_args!("{} iterations", mg.setup.rounds()),
            )?;
            item(out, "Precision", coarse_bits(mg.coarse_precision()))?;
            let smoother = match sm.smoother_type {
                Some(SmootherType::Gmres) => format!("GMRES({})", sm.number_of_steps.unwrap_or(4)),
                _ => format!(
                    "SAP ({} cycles, {} steps)",
                    sm.number_of_cycles.unwrap_or(4),
                    sm.number_of_steps.unwrap_or(6)
                ),
            };
            item(out, "Smoother", smoother)?;
            item(out, "Coarse D", coarse_solver(&l.solver_d(false)))?;
        }

        block(out, "Measure")?;
        let m = &self.measure;
        item(out, "Mesons", "correlators of every pair of quarks")?;
        if !m.momenta.is_empty() {
            item(out, "Momenta", format_args!("{:?}", m.momenta))?;
        }
        if m.proton {
            item(out, "Proton", "yes")?;
        }
        if let Some(t) = &m.three_point {
            item(
                out,
                "Three-point",
                format_args!(
                    "sink {}, t_sink = {}, currents {:?}, momenta {:?}",
                    t.sink, t.t_sink, t.currents, t.momenta
                ),
            )?;
        }
        for note in &self.notes {
            item(out, "Note", note)?;
        }
        Ok(())
    }

    fn write_multigrid(&self, out: &mut dyn Write, mg: &MultigridBlock) -> std::io::Result<()> {
        let l = &mg.level1;
        block(out, "MultiGrid")?;
        item(out, "Block", format_args!("{:?}", l.block_size))?;
        item(
            out,
            "Basis",
            format_args!("{} ({} test vectors)", mg.basis(), l.test_vectors(true)),
        )?;
        // The CPU has no half precision: P is in the precision of the cycle there.
        let p = match (self.main.backend, mg.basis_precision()) {
            (Backend::CudaBridge, BasisPrecision::Half) => "f16",
            (Backend::CudaBridge, BasisPrecision::Single) => "f32",
            _ => bits(mg.fine_precision()),
        };
        item(
            out,
            "Precision",
            format_args!(
                "fine {}, P {p}, coarse {}",
                bits(mg.fine_precision()),
                coarse_bits(mg.coarse_precision())
            ),
        )?;
        let setup = &mg.setup;
        let (rounds, gain) = setup.domain_wall_rounds();
        let bootstrap = match gain {
            None => format!("{rounds} bootstrap rounds"),
            Some(gain) => {
                format!("at most {rounds} bootstrap rounds (until the cycle solves the lowest Ritz vector to {gain:e})")
            }
        };
        let first = match &setup.checkpoint {
            Some(path) => format!("vectors of {}", path.display()),
            None => format!(
                "filter ({} vectors, {} rounds)",
                setup.filter_number_of_vectors, setup.filter_number_of_rounds
            ),
        };
        item(out, "Setup", format_args!("{first} + {bootstrap}"))?;
        item(
            out,
            "Smoother",
            format_args!(
                "Chebyshev ({} steps, [hi/{ratio}, hi])",
                mg.smoother.number_of_steps.unwrap_or(cheb_steps()),
                ratio = mg.smoother.interval_ratio
            ),
        )?;
        item(out, "Coarse D", coarse_solver(&l.solver_d(true)))?;
        let least = &mg.least_squares;
        if least.number_of_directions > 0 {
            item(
                out,
                "Least sq.",
                format_args!(
                    "{} lowest directions of the coarse D ({} rounds, |r|^2/|b|^2 < {:e})",
                    least.number_of_directions,
                    least.number_of_rounds,
                    least.convergence_criterion_squared
                ),
            )?;
        }
        item(out, "Coarse PV", coarse_solver(&l.solver_pv()))?;
        let mut extent = self.main.lattice_size;
        let mut levels = format!("L0 {extent:?}");
        let below = mg.super_blocks().into_iter().map(|b| [b; NDim]);
        for (k, by) in std::iter::once(l.block_size).chain(below).enumerate() {
            for mu in 0..NDim {
                extent[mu] /= by[mu];
            }
            levels += &format!(" -> L{} {extent:?}", k + 1);
        }
        if mg.levels_for_pauli_villars {
            levels += " (for D and D_PV)";
        }
        item(out, "Levels", levels)
    }
}

/// What will run, in a few lines: printed at the start so that the effect of the defaults
/// and of `operator_type` is visible.
impl fmt::Display for Params {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (m, fo, s) = (&self.main, &self.fopr, &self.solver);
        writeln!(
            f,
            "lattice {:?} on {}{}",
            m.lattice_size,
            m.backend,
            if m.backend == Backend::Simd {
                format!(" ({} lanes)", m.simd_lanes)
            } else {
                String::new()
            }
        )?;
        let shown = |x: Option<f64>| x.map_or("?".to_string(), |x| x.to_string());
        match fo.fermion_type {
            FermionType::DomainWall => writeln!(
                f,
                "{}: Ls = {}, M5 = {}, m = {}, m_PV = {}, b = {}, c = {}, α = {} (D_PV: {})",
                fo.fermion_type,
                fo.extent_of_5th_dimension
                    .map_or("?".to_string(), |l| l.to_string()),
                shown(fo.domain_wall_height),
                shown(fo.quark_mass),
                fo.quark_mass_pauli_villars,
                fo.coefficient_b,
                fo.coefficient_c,
                fo.neff_alpha,
                fo.neff_alpha_pauli_villars
            )?,
            FermionType::Wilson => writeln!(
                f,
                "{}: κ = {}",
                fo.fermion_type,
                shown(fo.hopping_parameter)
            )?,
            FermionType::Clover => writeln!(
                f,
                "{}: κ = {}, c_SW = {}",
                fo.fermion_type,
                shown(fo.hopping_parameter),
                shown(fo.clover_coefficient)
            )?,
        }
        for (k, q) in self.more_quarks().into_iter().enumerate() {
            writeln!(
                f,
                "quark {}: {}, κ = {}{}; {} source at {:?}",
                k + 2,
                q.fopr.fermion_type,
                shown(q.fopr.hopping_parameter),
                q.fopr
                    .clover_coefficient
                    .map_or(String::new(), |c| format!(", c_SW = {c}")),
                q.source.source_type,
                q.source.source_position
            )?;
        }
        if let Some(g) = &self.gauge_fixing {
            writeln!(
                f,
                "{} gauge fixing to {:e}",
                g.gauge_fixing_type, g.convergence_criterion_squared
            )?;
        }
        let operator = self.operator();
        let cg = s.solver_type == SolverType::Cg;
        write!(
            f,
            "{} on {}{}, to |r|²/|b|² < {:e}",
            s.solver_type,
            operator,
            match operator {
                OperatorType::PvRight => " (A′, α cancels)",
                OperatorType::PvLeft => " (left-preconditioned A′)",
                OperatorType::NormalLeft => " (CGNE)",
                OperatorType::EvenOdd if cg => " (the Schur complement on the even sites, CGNE)",
                OperatorType::EvenOdd => " (the Schur complement on the even sites)",
                OperatorType::Lexical if cg => " (D on the whole lattice, CGNE)",
                OperatorType::Lexical => " (D on the whole lattice)",
            },
            s.convergence_criterion_squared
        )?;
        if let Some(drop) = s.mixed() {
            write!(
                f,
                ", in mixed precision (CG in single precision, reliable updates in double precision at each fall of |r|² by {drop:e})"
            )?;
        }
        match (s.preconditioner_type, &self.multigrid) {
            (PreconditionerType::Multigrid, Some(mg)) if !fo.fermion_type.is_domain_wall() => {
                let (l, sm) = (&mg.level1, &mg.smoother);
                let coarse = l.solver_d(false);
                let smoother = match sm.smoother_type {
                    Some(SmootherType::Gmres) => {
                        format!("GMRES({})", sm.number_of_steps.unwrap_or(4))
                    }
                    _ => format!(
                        "SAP {} cycles × {} steps",
                        sm.number_of_cycles.unwrap_or(4),
                        sm.number_of_steps.unwrap_or(6)
                    ),
                };
                write!(
                    f,
                    "\npreconditioned by the multigrid of the whole lattice: {:?} blocks, {} test vectors, {} setup iterations; coarse {} to {:e} in {}; smoother {smoother}",
                    l.block_size,
                    l.test_vectors(false),
                    mg.setup.rounds(),
                    coarse.solver_type,
                    coarse.convergence_criterion_squared,
                    mg.coarse_precision(),
                )
            }
            (PreconditionerType::Multigrid, Some(mg)) => {
                let l = &mg.level1;
                write!(
                    f,
                    "\npreconditioned by the multigrid: {:?} blocks, {} test vectors; coarse {} (P†DP) to {:e} and {} ({}) to {:e} in {}, above the coarse lattice in {}; smoother Chebyshev {}/{}",
                    l.block_size,
                    l.test_vectors(true),
                    l.solver_d(true).solver_type,
                    l.solver_d(true).convergence_criterion_squared,
                    l.solver_pv().solver_type,
                    match (operator, l.solver_pv().solver_type) {
                        (OperatorType::NormalLeft, _) => "P†D†P".to_string(),
                        (_, SolverType::Cg) => format!(
                            "P†D_PV†P, regularized, ε {:e}",
                            l.solver_pv().tikhonov_epsilon
                        ),
                        _ => "P†D_PV†P".to_string(),
                    },
                    l.solver_pv().convergence_criterion_squared,
                    mg.coarse_precision(),
                    mg.fine_precision(),
                    mg.smoother.number_of_steps.unwrap_or(cheb_steps()),
                    mg.smoother.interval_ratio
                )?;
                let levels = mg.super_blocks();
                if !levels.is_empty() {
                    write!(
                        f,
                        "\nlevels below the coarse lattice for P†DP: super-blocks {levels:?} (V-cycle, the last solved exactly)"
                    )?;
                    if mg.levels_for_pauli_villars {
                        write!(f, "; for P†D_PV†P too (|H|⁻¹, added to the blocks)")?;
                    }
                }
                Ok(())
            }
            (PreconditionerType::Chebyshev, _) => {
                let c = s.chebyshev_settings();
                write!(
                    f,
                    "\npreconditioned by Chebyshev {}/{}",
                    c.number_of_steps, c.interval_ratio
                )
            }
            _ => write!(f, "\nno preconditioner"),
        }?;
        if let Some(src) = &self.source {
            write!(
                f,
                "\n{} source at {:?}, {} columns per solve: meson correlators{}",
                src.source_type,
                src.source_position,
                src.number_of_rhs_per_solve,
                if fo.fermion_type.is_domain_wall() {
                    " and the residual mass"
                } else {
                    ""
                }
            )?;
            let m = &self.measure;
            if !m.momenta.is_empty() {
                write!(f, ", also at the momenta n = {:?}", m.momenta)?;
            }
            if m.proton {
                write!(f, "; the proton")?;
            }
            if let Some(t) = &m.three_point {
                write!(
                    f,
                    "; a three-point function: sink {} {} time slices after the source, currents {:?} on {} at the momenta {:?}",
                    t.sink,
                    t.t_sink,
                    t.currents,
                    match t.current_on {
                        crate::app::config::CurrentOn::U => "u",
                        crate::app::config::CurrentOn::D => "d",
                    },
                    t.momenta
                )?;
            }
        }
        for note in &self.notes {
            write!(f, "\nnote: {note}")?;
        }
        Ok(())
    }
}
