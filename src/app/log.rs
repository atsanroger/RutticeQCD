//! The first and the last lines of a program's log: how it was built and where it runs, and
//! whether its results can be used.

use super::params::Backend;
use crate::Comm;
use std::io::Write;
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
    if comm.rank() != 0 {
        return Ok(());
    }
    let device = backend == Backend::CudaBridge;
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
        env!("RUTTICE_CUDA_BUILT_FOR")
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

/// The last lines: how the run ended, its solves and its time since `start`.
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
    let s = start.elapsed().as_secs();
    writeln!(out, "\n{RULE}")?;
    writeln!(
        out,
        "{how} | wall {:02}:{:02}:{:02} | {}",
        s / 3600,
        s / 60 % 60,
        s % 60,
        now()
    )?;
    writeln!(out, "{RULE}")
}
