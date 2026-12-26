//! The log of an HMC run and its data file: what will run, a row for each trajectory, the
//! averages.

use super::hmc::{
    ActionConfig, HmcConfig, HmcFermion, HmcMultigrid, HmcPreconditioner, HmcSolver, HmcSolverKind,
    SchemeConfig, StartConfig,
};
use super::log::{block, item, signed};
use super::params::VerboseLevel;
use crate::hmc::dwf_multigrid::KrylovRecord;
use crate::hmc::integrator::Worked;
use crate::hmc::{HmcTrajectory, SolveCost};
use crate::meter::Counts;
use crate::NDim;
use std::io::{Result, Write};
use std::path::Path;

/// The columns of the data file, those of the flow last.
const COLUMNS: &str = "trajectory  plaquette  dH  exp(-dH)  accepted  seconds  solves  iterations";

fn fermion(f: &HmcFermion) -> String {
    match f {
        HmcFermion::Wilson { kappa, .. } => format!("Wilson, kappa = {kappa}"),
        HmcFermion::Clover { kappa, csw, .. } => format!("clover, kappa = {kappa}, c_SW = {csw}"),
        HmcFermion::DomainWall {
            ls, m5, mass, b, c, ..
        } => format!("domain-wall, Ls = {ls}, M5 = {m5}, m = {mass}, b = {b}, c = {c}"),
    }
}

/// The blocks before the trajectories.
pub(super) fn write_head(
    config: &HmcConfig,
    out: &mut dyn Write,
    grid: [usize; NDim],
    plaquette: f64,
) -> Result<()> {
    block(out, "Main")?;
    if let Some(file) = &config.input {
        item(out, "Input", file.display())?;
    }
    item(out, "Lattice", format_args!("{:?}", config.lattice))?;
    let ranks: usize = grid.iter().product();
    let s = if ranks == 1 { "" } else { "s" };
    item(out, "Grid", format_args!("{ranks} rank{s} {grid:?}"))?;

    block(out, "Gauge")?;
    match &config.start {
        StartConfig::File { file, format } => {
            item(
                out,
                "File",
                format_args!("{} ({})", file.display(), format.name()),
            )?;
        }
        StartConfig::Cold => item(out, "Start", "cold (unit links)")?,
        StartConfig::Hot { seed } => item(out, "Start", format_args!("hot (seed {seed})"))?,
    }
    item(out, "Plaquette", format_args!("{plaquette:.15}"))?;
    match &config.gauge_smearing {
        Some(g) => item(
            out,
            "Smearing",
            format_args!("{g}, for the actions that ask"),
        )?,
        None => item(out, "Smearing", "none")?,
    }

    let h = &config.hmc;
    let ig = &h.integrator;
    block(out, "HMC")?;
    match ig.scheme {
        SchemeConfig::Leapfrog => item(out, "Integrator", "Leapfrog")?,
        SchemeConfig::Omelyan => item(
            out,
            "Integrator",
            format_args!("Omelyan (lambda = {})", ig.lambda),
        )?,
    }
    let steps: Vec<String> = ig
        .steps
        .iter()
        .enumerate()
        .map(|(level, n)| format!("level {level}: {n}"))
        .collect();
    item(out, "Steps", steps.join(", "))?;
    item(out, "Length", format_args!("tau = {}", h.trajectory_length))?;
    item(out, "Exp order", ig.exp_order)?;
    item(out, "Metropolis", if h.metropolis { "on" } else { "off" })?;
    let first = u64::from(h.first_trajectory) + 1;
    let last = u64::from(h.first_trajectory) + h.trajectories as u64;
    item(
        out,
        "Number",
        match h.trajectories {
            1 => format!("1 trajectory, {first}"),
            n => format!("{n} trajectories, {first} to {last}"),
        },
    )?;
    if let Some(m) = &config.flow {
        item(
            out,
            "Flow",
            format_args!("after every {} trajectories", m.interval),
        )?;
    }
    if let (Some(m), Some(((f, _), _))) = (&config.residual_mass, config.lightest_domain_wall()) {
        let sources = match m.sources {
            1 => "1 noise source".to_string(),
            n => format!("{n} noise sources"),
        };
        item(
            out,
            "m_res",
            format_args!(
                "after every {} trajectories, m = {}, {sources}, mean over t = {} to {}",
                m.interval,
                f.mass,
                m.minimum_time,
                config.lattice[3] - m.minimum_time
            ),
        )?;
    }
    if let (Some(every), Some(file)) = (config.output.save_every, &config.output.file) {
        item(
            out,
            "Saved",
            format_args!("{file} after every {every} trajectories"),
        )?;
    }
    if let Some(file) = &config.data_file {
        item(out, "Data file", file.display())?;
    }

    block(out, "Action")?;
    for (i, a) in config.actions.iter().enumerate() {
        write_action(a, config.action_name(i), out)?;
    }
    for note in config.notes() {
        item(out, "Note", note)?;
    }
    Ok(())
}

fn write_action(action: &ActionConfig, name: &str, out: &mut dyn Write) -> Result<()> {
    let links = |smeared: bool| if smeared { "smeared" } else { "thin" };
    let sites = |even_odd: bool| if even_odd { "even-odd" } else { "full lattice" };
    let (level, what, more, solver) = match action {
        ActionConfig::Plaquette { beta, level } => {
            (level, format!("plaquette, beta = {beta}"), None, None)
        }
        ActionConfig::Rectangle {
            beta,
            c_plaq,
            c_rect,
            level,
        } => (
            level,
            format!("rectangle, beta = {beta}, c_plaq = {c_plaq}, c_rect = {c_rect}"),
            None,
            None,
        ),
        ActionConfig::TwoFlavor {
            fermion: f,
            level,
            smeared,
            even_odd,
            solver,
        } => (
            level,
            format!("two flavors | {}", fermion(f)),
            Some(format!("{}, {} links", sites(*even_odd), links(*smeared))),
            Some((solver, false)),
        ),
        ActionConfig::TwoFlavorRatio {
            fermion: f,
            denominator,
            level,
            smeared,
            even_odd,
            solver,
        } => (
            level,
            format!("ratio | {}", fermion(f)),
            Some(format!(
                "over {} | {}, {} links",
                denominator
                    .as_ref()
                    .map_or("Pauli-Villars".to_string(), fermion),
                sites(*even_odd),
                links(*smeared)
            )),
            Some((solver, false)),
        ),
        ActionConfig::Rational {
            fermion: f,
            level,
            poles,
            bounds,
            power,
            smeared,
            solver,
            ..
        } => (
            level,
            format!("rational, power {}/{} | {}", power[0], power[1], fermion(f)),
            Some(format!(
                "{poles} poles on [{}, {}] | {} links",
                bounds[0],
                bounds[1],
                links(*smeared)
            )),
            Some((solver, true)),
        ),
    };
    item(out, name, format_args!("level {level} | {what}"))?;
    if let Some(more) = more {
        writeln!(out, "  {:<11}  {more}", "")?;
    }
    if let Some((solver, rational)) = solver {
        write_solver(solver, rational, out)?;
    }
    Ok(())
}

/// The solver, its stops and its preconditioner; `rational`: of a rational action, multi-shift CG
/// unless it asks for another.
fn write_solver(s: &HmcSolver, rational: bool, out: &mut dyn Write) -> Result<()> {
    let mut line = |name: &str, value: String| writeln!(out, "    {name:<9}: {value}");
    let mut kind = match s.kind {
        None if rational => "multi-shift CG".to_string(),
        Some(HmcSolverKind::Cg) if rational => "CG pole by pole".to_string(),
        None | Some(HmcSolverKind::Cg) => "CG".to_string(),
        Some(HmcSolverKind::Bicgstab) => "BiCGStab".to_string(),
        Some(HmcSolverKind::Fgmres) => format!("FGMRES({})", s.restart),
        Some(HmcSolverKind::Gcr) => format!("GCR({})", s.restart),
        Some(HmcSolverKind::MultishiftCg) => "multi-shift CG".to_string(),
    };
    if let Some(inner) = s.mixed {
        kind += &format!(" (mixed precision, inner {inner:e})");
    }
    if s.neff_alpha != 1.0 {
        kind += &format!(", alpha = {}", s.neff_alpha);
    }
    if s.initial_guess > 0 {
        kind += &format!(", initial guess from {} solves", s.initial_guess);
    }
    line("Solver", kind)?;
    line(
        "Stopping",
        format!(
            "|r|^2/|b|^2 < {:e} (energy {:e}, max_iter = {}, max_restart = {})",
            s.tolerance_squared,
            s.energy_tolerance_squared,
            s.max_iterations,
            s.max_restarts.map_or(10, |r| r.max(1))
        ),
    )?;
    match (s.preconditioner, &s.multigrid) {
        (Some(HmcPreconditioner::Chebyshev), _) => line(
            "Precond",
            format!(
                "Chebyshev ({} steps, [hi/{}, hi])",
                s.chebyshev.steps, s.chebyshev.ratio
            ),
        ),
        (
            Some(HmcPreconditioner::Multigrid),
            Some(HmcMultigrid::Wilson {
                params,
                refresh_every,
                reuse,
            }),
        ) => {
            line(
                "Precond",
                format!(
                    "MultiGrid, block {:?}, {} test vectors",
                    params.block, params.num_test_vectors
                ),
            )?;
            line(
                "MG cache",
                format!(
                    "refresh_interval {refresh_every}, reuse {}",
                    reuse.map_or("none".to_string(), |r| r.to_string())
                ),
            )
        }
        (
            Some(HmcPreconditioner::Multigrid),
            Some(HmcMultigrid::DomainWall {
                settings,
                refresh_every,
                inner_tolerance_squared,
                rebuild_growth,
                through_d,
                stop_on_failure,
            }),
        ) => {
            let inner = match inner_tolerance_squared {
                Some(t) => format!("< {t:e}"),
                None => "as each round needs".to_string(),
            };
            line(
                "Precond",
                format!(
                    "MultiGrid, block {:?}, {} test vectors, inner |r|^2/|b|^2 {inner}",
                    settings.block,
                    2 * settings.test_vectors
                ),
            )?;
            line(
                "D^dag",
                if *through_d {
                    "Through_D"
                } else {
                    "Gamma5_cycle"
                }
                .to_string(),
            )?;
            let growth = match rebuild_growth {
                0.0 => "no cache".to_string(),
                g => format!("rebuilt where the iterations grow {g} times"),
            };
            line(
                "MG cache",
                format!("{growth}, refresh_interval {refresh_every}"),
            )?;
            line(
                "If failure",
                match stop_on_failure {
                    true => "the run stops",
                    false => "CG finishes the solve",
                }
                .to_string(),
            )
        }
        _ => line("Precond", "none".to_string()),
    }
}

pub(super) fn trajectory_head(out: &mut dyn Write) -> Result<()> {
    block(out, "Trajectory")?;
    writeln!(
        out,
        "  {:>8}  {:<17}  {:>13}  {:>8}  {:>9}   Status",
        "Number", "Plaquette", "dH", "exp(-dH)", "Time (s)"
    )
}

/// A force or an energy of the action `name` is there: the messages about it, and by `level` its
/// solves and its size.
pub(super) fn worked(
    out: &mut dyn Write,
    level: VerboseLevel,
    name: &str,
    worked: &Worked,
) -> Result<()> {
    if level.steps() {
        for solve in &worked.solves {
            if let Some((why, seconds)) = solve.made {
                writeln!(out, "    {name} multigrid made in {seconds:.1} s ({why})")?;
            }
            let of = |f: &dyn Fn(&KrylovRecord) -> String| -> String {
                let each: Vec<String> = solve.krylov.iter().map(f).collect();
                each.join(" + ")
            };
            let iterations = of(&|k| {
                let stalled = if k.converged { "" } else { " (not converged)" };
                format!("{}{stalled}", k.iterations)
            });
            writeln!(
                out,
                "    {name} solve {}: {iterations} iterations | coarse D {} | coarse PV {} | {:.1} s",
                solve.number,
                of(&|k| format!("{:.0}", k.coarse[0])),
                of(&|k| format!("{:.0}", k.coarse[1])),
                solve.seconds
            )?;
            if level == VerboseLevel::Paranoiac {
                for k in &solve.krylov {
                    let steps: Vec<String> =
                        k.residuals.iter().map(|r| format!("{r:.1e}")).collect();
                    writeln!(out, "      |r|^2/|b|^2 {}", steps.join(" "))?;
                }
            }
        }
        if let Some(force) = worked.force {
            writeln!(out, "    {name} force: |F|^2/2 = {force:.4e}")?;
        }
    }
    out.flush()
}

/// The row of trajectory `n`, its work, and a line for each action with solves.
pub(super) fn trajectory(
    out: &mut dyn Write,
    n: u32,
    t: &HmcTrajectory,
    (seconds, work): (f64, &Counts),
    costs: &[(&str, SolveCost)],
) -> Result<()> {
    writeln!(
        out,
        "  {n:>8}  {:.15}  {:>13}  {:>8.6}  {seconds:>9.1}   {}",
        t.plaquette,
        signed(t.delta_h, 6),
        (-t.delta_h).exp(),
        if t.accepted { "ACCEPTED" } else { "REJECTED" }
    )?;
    let (flops, bytes) = (work.total_flops(), work.total_bytes());
    writeln!(
        out,
        "    {:<11}: {flops:.2e} Flop | {:.1} GFlop/s | {:.2} Flop/B",
        "Work",
        flops / seconds * 1e-9,
        if bytes > 0.0 { flops / bytes } else { 0.0 }
    )?;
    for (name, c) in costs {
        let rescued = match c.finished_by_cg {
            0 => String::new(),
            n => format!(" ({n} finished by CG after the multigrid)"),
        };
        let multigrid = match c.rebuilds + c.reuses {
            0 => String::new(),
            _ => format!(
                " | MG setup {:.2} s, rebuild {:.2} s, rebuilds {}, reuses {}",
                c.setup_seconds, c.rebuild_seconds, c.rebuilds, c.reuses
            ),
        };
        writeln!(
            out,
            "    {name:<11}: {} solves{rescued} | {} iterations | {:.2} s{multigrid}",
            c.solves, c.iterations, c.seconds
        )?;
    }
    out.flush()
}

/// The averages over the trajectories of a run.
#[derive(Default)]
pub(super) struct Averages {
    pub(super) trajectories: usize,
    accepted: usize,
    plaquette: f64,
    delta_h: f64,
    exp: f64,
}

impl Averages {
    pub(super) fn add(&mut self, t: &HmcTrajectory) {
        self.trajectories += 1;
        self.accepted += usize::from(t.accepted);
        self.plaquette += t.plaquette;
        self.delta_h += t.delta_h;
        self.exp += (-t.delta_h).exp();
    }

    pub(super) fn write(&self, out: &mut dyn Write) -> Result<()> {
        block(out, "Summary")?;
        if self.trajectories == 0 {
            return item(out, "Number", "no trajectories");
        }
        let n = self.trajectories as f64;
        item(
            out,
            "Acceptance",
            format_args!(
                "{:.3} ({}/{})",
                self.accepted as f64 / n,
                self.accepted,
                self.trajectories
            ),
        )?;
        item(
            out,
            "<Plaquette>",
            format_args!("{:.12}", self.plaquette / n),
        )?;
        item(out, "<dH>", signed(self.delta_h / n, 6))?;
        item(out, "<exp(-dH)>", format_args!("{:.6}", self.exp / n))
    }
}

/// The data file of `Output.file`: a row of numbers for each trajectory, on the disk as soon as
/// the trajectory is over. A run adds its rows to those of the runs before it.
pub(super) struct DataFile(std::fs::File);

impl DataFile {
    /// `flow`, `residual_mass`: whether the run measures them.
    pub(super) fn open(path: &Path, (flow, residual_mass): (bool, bool)) -> Result<Self> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        let flow = if flow {
            "  t0/a^2  t  Q_clover  Q_imp"
        } else {
            ""
        };
        let residual_mass = if residual_mass { "  m_res" } else { "" };
        writeln!(file, "# {COLUMNS}{flow}{residual_mass}")?;
        Ok(Self(file))
    }

    /// `flow`: the columns of the flow (t0/a², t, Q_clover, Q_imp) where the run measures it, and
    /// `residual_mass` the one after them.
    pub(super) fn row(
        &mut self,
        n: u32,
        t: &HmcTrajectory,
        seconds: f64,
        costs: &[(&str, SolveCost)],
        (flow, residual_mass): (Option<[f64; 4]>, Option<f64>),
    ) -> Result<()> {
        let solves: usize = costs.iter().map(|c| c.1.solves).sum();
        let iterations: usize = costs.iter().map(|c| c.1.iterations).sum();
        let flow: String = flow.map_or(String::new(), |f| {
            f.iter().map(|x| format!("  {x:.6}")).collect()
        });
        let residual_mass = residual_mass.map_or(String::new(), |m| format!("  {m:.6e}"));
        // One write for the row: a run that is stopped leaves whole rows.
        let row = format!(
            "{n:8}  {:.15}  {}  {:.6}  {}  {seconds:.1}  {solves}  {iterations}{flow}{residual_mass}\n",
            t.plaquette,
            signed(t.delta_h, 6),
            (-t.delta_h).exp(),
            u8::from(t.accepted)
        );
        self.0.write_all(row.as_bytes())?;
        self.0.sync_data()
    }
}
