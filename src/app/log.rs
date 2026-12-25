//! The first and the last lines of a program's log: how it was built and where it runs, and
//! whether its results can be used.

use super::params::{Backend, VerboseLevel};
use crate::meter::Counts;
use crate::solver::preconditioner::multigrid::CoarseSteps;
use crate::Comm;
use std::io::Write;
use std::rc::Rc;
use std::time::Instant;

const RULE: &str =
    "================================================================================";

/// The solves of a run and how many of them did not reach their tolerance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub solves: usize,
    pub not_converged: usize,
}

impl Outcome {
    pub(crate) fn add(&mut self, converged: bool) {
        self.solves += 1;
        self.not_converged += usize::from(!converged);
    }
}

impl VerboseLevel {
    /// The solves are printed step by step, or one by one.
    pub(super) fn steps(self) -> bool {
        matches!(self, Self::Detailed | Self::Paranoiac)
    }
}

/// A log on its way out: what `notice` has to say comes before the next line.
pub(super) struct Log<'o> {
    out: &'o mut dyn Write,
    /// The last line is complete.
    line_over: bool,
}

impl<'o> Log<'o> {
    pub(super) fn new(out: &'o mut dyn Write) -> Self {
        let line_over = true;
        Self { out, line_over }
    }
}

impl Write for Log<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.line_over {
            for line in crate::notice::take() {
                writeln!(self.out, "{line}")?;
            }
        }
        let n = self.out.write(buf)?;
        if n > 0 {
            self.line_over = buf[n - 1] == b'\n';
        }
        Ok(n)
    }

    /// What `notice` has to say comes out too, without waiting for the next line.
    fn flush(&mut self) -> std::io::Result<()> {
        if self.line_over {
            for line in crate::notice::take() {
                writeln!(self.out, "{line}")?;
            }
        }
        self.out.flush()
    }
}

/// The local time now as `2026-12-22T14:06:19+09:00`.
fn now() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let east = seconds_east_of_utc(seconds);
    let c = crate::io::Calendar::of((seconds + east) as usize);
    let zone = match east {
        0 => "Z".to_string(),
        _ => format!(
            "{}{:02}:{:02}",
            if east < 0 { '-' } else { '+' },
            east.abs() / 3600,
            east.abs() / 60 % 60
        ),
    };
    format!(
        "{}-{:02}-{:02}T{:02}:{:02}:{:02}{zone}",
        c.year, c.month, c.day, c.hour, c.minute, c.second
    )
}

/// How far the local time is ahead of UTC at `seconds` after 1970-01-01; 0 where the system does
/// not say.
#[cfg(target_os = "linux")]
fn seconds_east_of_utc(seconds: i64) -> i64 {
    // SAFETY: a `tm` is numbers and a pointer, for which zeros are values.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: both pointers are to living variables of the types asked for.
    match unsafe { libc::localtime_r(&seconds, &mut tm) }.is_null() {
        true => 0,
        false => tm.tm_gmtoff,
    }
}

#[cfg(not(target_os = "linux"))]
fn seconds_east_of_utc(_seconds: i64) -> i64 {
    0
}

/// `x` with `digits` digits after the point, the exponent with its sign and two digits.
pub(super) fn scientific(x: f64, digits: usize) -> String {
    let s = format!("{x:.digits$e}");
    match s
        .split_once('e')
        .and_then(|(m, e)| Some((m, e.parse::<i32>().ok()?)))
    {
        Some((mantissa, e)) => format!("{mantissa}e{e:+03}"),
        // Infinities and NaN have no exponent.
        None => s,
    }
}

/// `scientific` with the sign of a positive number too.
pub(super) fn signed(x: f64, digits: usize) -> String {
    let sign = if x.is_sign_negative() { "" } else { "+" };
    format!("{sign}{}", scientific(x, digits))
}

/// The title of a block of the log.
pub(super) fn block(out: &mut dyn Write, title: &str) -> std::io::Result<()> {
    writeln!(out, "\n[{title}]")
}

/// One line of a block.
pub(super) fn item(
    out: &mut dyn Write,
    name: &str,
    value: impl std::fmt::Display,
) -> std::io::Result<()> {
    writeln!(out, "  {name:<11}: {value}")
}

/// The steps of a solve in the log as they are made: of the outer solver from `Detailed` on, with
/// one line for each coarse solve, and with every step of those for `Paranoiac`.
pub(super) struct StepLog<'o> {
    /// The right-hand sides and the solver.
    name: String,
    level: VerboseLevel,
    coarse: Option<Rc<CoarseSteps>>,
    out: &'o mut dyn Write,
}

impl<'o> StepLog<'o> {
    /// `tries`: the solves of these right-hand sides before this one that were corrections.
    pub(super) fn new(
        params: &super::params::Params,
        label: &str,
        tries: usize,
        coarse: Option<Rc<CoarseSteps>>,
        out: &'o mut dyn Write,
    ) -> Self {
        let correction = match tries {
            0 => String::new(),
            n => format!(" correction {n}"),
        };
        let name = format!("{label}{correction} {}", params.solver.solver_type);
        Self::named(name, params.main.verbose_level, coarse, out)
    }

    pub(super) fn named(
        name: String,
        level: VerboseLevel,
        coarse: Option<Rc<CoarseSteps>>,
        out: &'o mut dyn Write,
    ) -> Self {
        let log = Self {
            name,
            level,
            coarse,
            out,
        };
        if let (true, Some(coarse)) = (log.on(), &log.coarse) {
            coarse.record();
        }
        log
    }

    fn on(&self) -> bool {
        self.level.steps()
    }

    /// A step of the outer solver, after the coarse solves that led to it.
    pub(super) fn step(&mut self, iteration: usize, relative: &[f64]) {
        if !self.on() {
            return;
        }
        self.coarse_solves();
        // A closed pipe is seen by the lines of the run itself.
        let _ = writeln!(
            self.out,
            "    {} step {iteration:4}: |r|^2/|b|^2 {}",
            self.name,
            values(relative)
        );
        let _ = self.out.flush();
    }

    /// The coarse solves since the last line.
    pub(super) fn coarse_solves(&mut self) {
        let solves = self.coarse.as_ref().map_or(Vec::new(), |c| c.take());
        for solve in solves {
            let name = format!("      coarse {:<2} {}", solve.factor, solve.solver);
            if self.level == VerboseLevel::Paranoiac {
                for (iteration, relative) in &solve.steps {
                    let _ = writeln!(self.out, "{name} step {iteration:4}: {}", values(relative));
                }
            } else if let Some((iterations, relative)) = solve.steps.last() {
                let _ = writeln!(
                    self.out,
                    "{name}: {iterations} iterations, |r|^2/|b|^2 {}",
                    values(relative)
                );
            }
        }
    }
}

/// The residuals of at most four vectors, or the largest of more.
fn values(relative: &[f64]) -> String {
    if relative.len() > 4 {
        let largest = relative.iter().fold(0.0_f64, |m, r| m.max(*r));
        return format!("{largest:.3e} (largest of {})", relative.len());
    }
    let texts: Vec<String> = relative.iter().map(|x| format!("{x:.3e}")).collect();
    texts.join(" ")
}

/// The block of the times, the work and the memory of a run.
pub(super) struct Performance<'a> {
    /// The parts of the run with their seconds.
    pub(super) timing: Vec<(String, f64)>,
    /// The seconds of the run.
    pub(super) total: f64,
    /// The part that did `work`, in `seconds`.
    pub(super) part: &'a str,
    pub(super) seconds: f64,
    pub(super) work: &'a Counts,
    /// Wilson sweeps per right-hand side, where they are counted.
    pub(super) sweeps: Option<f64>,
    /// The peak memory of the device in bytes, and all it has.
    pub(super) device: Option<(usize, Option<usize>)>,
}

impl Performance<'_> {
    /// Every process calls it: the work is summed over them.
    pub(super) fn write(&self, out: &mut dyn Write, comm: &dyn Comm) -> std::io::Result<()> {
        let work = self.work.over_processes(comm);
        let ranks = comm.size();
        block(out, "Performance")?;
        writeln!(out, "  Timing")?;
        for (name, s) in &self.timing {
            writeln!(
                out,
                "    {name:<18}: {s:>8.2} s   ({:>4.1}%)",
                100.0 * s / self.total
            )?;
        }
        writeln!(out, "    {:<18}: {:>8.2} s", "Total", self.total)?;

        let (flops, bytes) = (work.total_flops(), work.total_bytes());
        let of = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
        let who = match ranks {
            1 => "1 rank".to_string(),
            n => format!("all {n} ranks"),
        };
        writeln!(
            out,
            "\n  {} Throughput ({who}; Flop as {}; byte model = min kernel traffic)",
            self.part,
            crate::meter::flop_scheme()
        )?;
        let rate = |by: f64| {
            format!(
                "{:.2e} Flop | {:>7.1} GFlop/s | {:>7.1} GB/s",
                flops / by,
                of(flops / by, self.seconds) * 1e-9,
                of(bytes / by, self.seconds) * 1e-9
            )
        };
        let intensity = of(flops, bytes);
        writeln!(
            out,
            "    {:<18}: {} | {intensity:.2} Flop/B",
            "Total",
            rate(1.0)
        )?;
        if ranks > 1 {
            writeln!(out, "    {:<18}: {}", "Per rank", rate(ranks as f64))?;
        }

        if let Some(average) = self.sweeps {
            writeln!(
                out,
                "    {:<18}: {average:.1} per right-hand side",
                "Wilson sweeps"
            )?;
        }

        writeln!(
            out,
            "\n  {} Flop Breakdown (share by work and precision)",
            self.part
        )?;
        for (kind, precision, f, b) in work.kinds() {
            writeln!(
                out,
                "    {:<8} {precision:<9}: {:>5.1}%   ({:.2} Flop/B)",
                format!("{kind:?}"),
                100.0 * of(f, flops),
                of(f, b)
            )?;
        }

        writeln!(out, "\n  Memory (rank 0)")?;
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        if let Some((peak, whole)) = self.device {
            let whole = whole.map_or(String::new(), |w| format!(" / {:.2} GiB", gib(w)));
            writeln!(out, "    {:<18}: {:>6.2} GiB{whole}", "GPU peak", gib(peak))?;
        }
        if let Some((_, peak)) = super::memory_usage() {
            writeln!(out, "    {:<18}: {peak:>6.2} GiB", "Host RSS peak")?;
        }
        Ok(())
    }
}

/// The CPU's name as Linux gives it.
fn cpu_name() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("model name"))?;
    Some(line.split_once(':')?.1.trim().to_string())
}

/// The first lines: the version, the build as `build.rs` found it, the hardware of rank 0 and the
/// processes. Every process calls it; `out` is written on rank 0.
pub(super) fn banner(
    out: &mut dyn Write,
    comm: &dyn Comm,
    backend: Backend,
) -> std::io::Result<()> {
    let device = backend == Backend::CudaBridge;
    #[cfg(feature = "cuda-bridge")]
    if device && comm.size() > 1 {
        crate::backend::cuda_bridge::warn_of_shared_devices(comm);
    }
    if comm.rank() != 0 {
        return Ok(());
    }
    let or = |text: &str, none: &str| match text.is_empty() {
        true => none.to_string(),
        false => text.to_string(),
    };
    writeln!(out, "{RULE}")?;
    writeln!(
        out,
        "RutticeQCD {} (git {}) | {}",
        env!("CARGO_PKG_VERSION"),
        env!("RUTTICE_GIT"),
        now()
    )?;
    writeln!(
        out,
        "Backend : {backend} (Features: {})",
        or(env!("RUTTICE_FEATURES"), "none")
    )?;
    writeln!(
        out,
        "Rust    : {} | opt-level={} | RUSTFLAGS=\"{}\"",
        env!("RUTTICE_RUSTC"),
        env!("RUTTICE_OPT_LEVEL"),
        env!("RUTTICE_RUSTFLAGS")
    )?;
    #[cfg(feature = "cuda-bridge")]
    writeln!(
        out,
        "CUDA    : nvcc {} | flags=\"{}\" | arch=sm_{}",
        env!("RUTTICE_NVCC"),
        env!("RUTTICE_CUDA_FLAGS"),
        env!("RUTTICE_CUDA_BUILT_FOR").replace(';', ",sm_")
    )?;
    let threads = rayon::current_num_threads();
    writeln!(
        out,
        "CPU     : {} ({threads} thread{} per process)",
        cpu_name().unwrap_or_else(|| "unknown".into()),
        if threads == 1 { "" } else { "s" }
    )?;
    #[cfg(feature = "cuda-bridge")]
    if device {
        match crate::backend::cuda_bridge::device_info() {
            Some(gpu) => writeln!(out, "GPU     : {gpu}")?,
            None => writeln!(out, "GPU     : none found")?,
        }
    }
    #[cfg(not(feature = "cuda-bridge"))]
    let _ = device;
    if let Some(library) = comm.library() {
        writeln!(out, "MPI     : {library} | {} processes", comm.size())?;
    }
    writeln!(out, "{RULE}")?;
    build_table(out)
}

/// The answer to `--version`.
pub(super) fn version(out: &mut dyn Write) -> std::io::Result<()> {
    writeln!(
        out,
        "RutticeQCD {} (git {})",
        env!("CARGO_PKG_VERSION"),
        env!("RUTTICE_GIT")
    )?;
    build_table(out)
}

/// How the program was compiled, laid out as the summary that the Makefile of Bridge++ prints.
fn build_table(out: &mut dyn Write) -> std::io::Result<()> {
    let yes = |on: bool| if on { "yes" } else { "no" };
    let options = [
        ("ruttice", env!("CARGO_PKG_VERSION")),
        ("git", env!("RUTTICE_GIT")),
        ("target", env!("RUTTICE_TARGET")),
        ("profile", env!("RUTTICE_PROFILE")),
        ("cuda-bridge", yes(cfg!(feature = "cuda-bridge"))),
        ("mpi", yes(cfg!(feature = "mpi"))),
        ("nccl", yes(cfg!(feature = "nccl"))),
        ("hdf5", yes(cfg!(feature = "hdf5"))),
        ("debug-assertions", yes(cfg!(debug_assertions))),
    ];
    let compilers = [
        ("RUSTC", env!("RUTTICE_RUSTC")),
        ("RUSTFLAGS", env!("RUTTICE_RUSTFLAGS")),
        ("opt-level", env!("RUTTICE_OPT_LEVEL")),
        ("debug", env!("RUTTICE_DEBUG")),
        ("target-cpu", env!("RUTTICE_TARGET_CPU")),
        ("SIMD", env!("RUTTICE_TARGET_FEATURES")),
        #[cfg(feature = "cuda-bridge")]
        ("NVCC", env!("RUTTICE_CUDA_COMPILER")),
        #[cfg(feature = "cuda-bridge")]
        ("NVCCFLAGS", env!("RUTTICE_CUDA_FLAGS_ALL")),
        #[cfg(feature = "cuda-bridge")]
        ("arithmetic", env!("RUTTICE_CUDA_MATH")),
        #[cfg(feature = "cuda-bridge")]
        ("CXX", env!("RUTTICE_CXX")),
    ];
    block(out, "Compilation Environment Summary")?;
    writeln!(out, "  Options:")?;
    for (name, value) in options {
        writeln!(out, "    {name:<17}= {value}")?;
    }
    writeln!(out, "\n  Compiler and options:")?;
    for (name, value) in compilers {
        writeln!(out, "    {name:<17}= {value}")?;
    }
    Ok(())
}

/// The last lines: how the run ended, its solves, its warnings and its time since `start`.
pub(super) fn last_lines(
    out: &mut dyn Write,
    result: Result<&Outcome, &str>,
    start: Instant,
) -> std::io::Result<()> {
    let how = match result {
        Ok(o) => {
            let s = if o.solves == 1 { "" } else { "s" };
            match (o.solves, o.not_converged) {
                (0, _) => "Finished".to_string(),
                (n, 0) => format!("Finished: {n} solve{s}, all converged"),
                (n, bad) => format!("Finished: {n} solve{s}, {bad} NOT converged"),
            }
        }
        Err(why) => format!("FAILED: {}", why.lines().next().unwrap_or("")),
    };
    let warnings = match crate::notice::warnings() {
        1 => "1 warning".to_string(),
        n => format!("{n} warnings"),
    };
    let s = start.elapsed().as_secs();
    writeln!(out, "\n{RULE}")?;
    writeln!(
        out,
        "{how} | {warnings} | wall {:02}:{:02}:{:02} | {}",
        s / 3600,
        s / 60 % 60,
        s % 60,
        now()
    )?;
    writeln!(out, "{RULE}")
}
