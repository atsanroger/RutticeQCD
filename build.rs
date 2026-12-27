//! With the feature `cuda-bridge`: builds the CUDA library of `cuda_bridge/` with cmake and
//! links it and the CUDA runtime. Without it: nothing.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    describe_build();
    if std::env::var_os("CARGO_FEATURE_CUDA_BRIDGE").is_none() {
        return;
    }
    println!("cargo:rerun-if-changed=cuda_bridge");
    println!("cargo:rerun-if-env-changed=RUTTICE_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=PATH");
    let (cuda, from) = toolkit();
    let nvcc = cuda.join("bin/nvcc");
    let cuda_lib = runtime_dir(&cuda).unwrap_or_else(|| {
        panic!(
            "no libcudart.so in {0}/lib64 or {0}/lib; {1}",
            cuda.display(),
            SET_CUDA_HOME
        )
    });
    println!(
        "cargo:warning=using CUDA at {} (from {from})",
        cuda.display()
    );
    let source = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("cuda_bridge");
    let build = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("cuda_bridge");
    // A cmake build made with another nvcc is made again from nothing: cmake would delete its
    // cache itself and configure without the options given here (the architectures among them).
    if configured_with(&build).is_some_and(|old| old != nvcc) {
        std::fs::remove_dir_all(&build).unwrap();
    }
    std::fs::create_dir_all(&build).unwrap();
    let arch = architectures();
    println!("cargo:warning=CUDA kernels compiled for sm {arch} (RUTTICE_CUDA_ARCH to change)");
    let run = |command: &mut Command| {
        let status = command.status().expect("cmake runs");
        assert!(status.success(), "{command:?} failed");
    };
    run(Command::new("cmake")
        .arg(&source)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg(format!("-DCMAKE_CUDA_ARCHITECTURES={arch}"))
        .arg(format!("-DCMAKE_CUDA_COMPILER={}", nvcc.display()))
        .arg(format!("-DCUDAToolkit_ROOT={}", cuda.display()))
        .current_dir(&build));
    // As many nvcc at once as cargo has jobs: each takes much memory, and a login node has more
    // cores than memory for them.
    let jobs = std::env::var("NUM_JOBS").unwrap_or_else(|_| "1".to_string());
    run(Command::new("cmake")
        .args([
            "--build",
            ".",
            "--target",
            "bridge_cuda_static",
            "-j",
            &jobs,
        ])
        .current_dir(&build));
    describe_cuda_build(&build, &nvcc);
    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-lib=static=bridge_cuda_static");
    // The runtime, and cuSOLVER and cuBLAS for the dense matrices of the last level below the
    // coarse lattice, all of this toolkit: where a library is not next to the runtime (the HPC
    // SDK keeps them in math_libs), its directory is named here, so that the linker never takes
    // another toolkit's from the system directories. The rpath finds them where the run sets
    // no LD_LIBRARY_PATH; one that is set comes first.
    let math_lib = math_dir(&cuda, &cuda_lib);
    let dirs = if math_lib == cuda_lib {
        vec![&cuda_lib]
    } else {
        vec![&cuda_lib, &math_lib]
    };
    for dir in dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cusolver");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    // NCCL for the exchanges between the devices: NCCL_HOME (lib, include), or the system's.
    if std::env::var_os("CARGO_FEATURE_NCCL").is_some() {
        println!("cargo:rerun-if-env-changed=NCCL_HOME");
        if let Some(home) = std::env::var_os("NCCL_HOME") {
            let home = PathBuf::from(home);
            for lib in [home.join("lib64"), home.join("lib")] {
                if lib.is_dir() {
                    println!("cargo:rustc-link-search=native={}", lib.display());
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
                }
            }
        }
        println!("cargo:rustc-link-lib=dylib=nccl");
    }
}

/// Gives the crate what the log says of the build (`app::log`): only what cargo, rustc and git say.
fn describe_build() {
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    let set = |name: &str, value: &str| println!("cargo:rustc-env={name}={value}");
    set("RUTTICE_GIT", &commit().unwrap_or("unknown".into()));
    let version = first_line(Command::new(var("RUSTC")).arg("--version"));
    let version = version.unwrap_or("rustc".into());
    let short: Vec<&str> = version.split_whitespace().take(2).collect();
    set("RUTTICE_RUSTC", &short.join(" "));
    let flags = var("CARGO_ENCODED_RUSTFLAGS").replace('\u{1f}', " ");
    set("RUTTICE_RUSTFLAGS", &flags);
    // Cargo does not say lto and codegen-units: the profile of Cargo.toml has them. Its name is
    // the directory of the build, `<profile>/build/<package>/out`.
    let out = PathBuf::from(var("OUT_DIR"));
    let profile = out.ancestors().nth(3).and_then(|dir| dir.file_name());
    let profile = profile.map_or("unknown".into(), |name| name.to_string_lossy());
    let cpu = flags
        .split("target-cpu=")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next());
    set("RUTTICE_OPT_LEVEL", &var("OPT_LEVEL"));
    set("RUTTICE_PROFILE", &profile);
    set("RUTTICE_DEBUG", &var("DEBUG"));
    set("RUTTICE_TARGET", &var("TARGET"));
    set("RUTTICE_TARGET_CPU", cpu.unwrap_or("default"));
    // Of the many features of a CPU, the vector instructions the kernels are compiled for.
    let has = var("CARGO_CFG_TARGET_FEATURE");
    let vector: Vec<&str> = has
        .split(',')
        .filter(|f| {
            matches!(
                *f,
                "sse2" | "avx" | "avx2" | "fma" | "avx512f" | "neon" | "sve"
            )
        })
        .collect();
    set("RUTTICE_TARGET_FEATURES", &vector.join(","));
    let features: Vec<&str> = ["cuda-bridge", "mpi", "nccl", "hdf5"]
        .into_iter()
        .filter(|f| {
            let name = f.to_uppercase().replace('-', "_");
            std::env::var_os(format!("CARGO_FEATURE_{name}")).is_some()
        })
        .collect();
    set("RUTTICE_FEATURES", &features.join(", "));
}

/// What the program is compiled from, so that a log can be traced to its source: a commit and,
/// where the source has changes not committed, a hash of them (`git diff HEAD -- <BUILT_FROM> | git
/// hash-object --stdin`). Watched, so that a new commit or change is seen; none outside a git
/// checkout.
fn commit() -> Option<String> {
    let git = |args: &[&str]| first_line(Command::new("git").args(args));
    // The checkout must be of this package, not of a directory around an unpacked copy.
    let top = std::fs::canonicalize(git(&["rev-parse", "--show-toplevel"])?).ok()?;
    if top != std::fs::canonicalize(std::env::var_os("CARGO_MANIFEST_DIR")?).ok()? {
        return None;
    }
    let mut watched = vec!["HEAD".to_string(), "packed-refs".to_string()];
    watched.extend(git(&["symbolic-ref", "-q", "HEAD"]));
    for name in watched {
        let path = git(&["rev-parse", "--git-path", &name])?;
        // A path that does not exist would run this script at every build.
        if Path::new(&path).exists() {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    for path in BUILT_FROM.iter().filter(|path| Path::new(path).exists()) {
        println!("cargo:rerun-if-changed={path}");
    }
    let head = git(&["rev-parse", "--short", "HEAD"])?;
    let in_source = |args: &[&str]| {
        let mut command = Command::new("git");
        command.args(args).arg("--").args(BUILT_FROM);
        command
    };
    if first_line(&mut in_source(&["status", "--porcelain"])).is_none() {
        return Some(head);
    }
    let diff = in_source(&["diff", "HEAD"]).output().ok()?.stdout;
    let hash = hash_of(&diff)?;
    Some(format!("{head} with changes {}", hash.get(..7)?))
}

/// The files a program is compiled from.
const BUILT_FROM: [&str; 6] = [
    "src",
    "apps",
    "cuda_bridge",
    "build.rs",
    "Cargo.toml",
    "Cargo.lock",
];

/// The hash git gives to a file with these contents.
fn hash_of(contents: &[u8]) -> Option<String> {
    let mut git = Command::new("git")
        .args(["hash-object", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .ok()?;
    git.stdin.take()?.write_all(contents).ok()?;
    let out = git.wait_with_output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    Some(text.trim().to_string())
}

/// The first line a command prints, if it succeeds.
fn first_line(command: &mut Command) -> Option<String> {
    let out = command.output().ok().filter(|out| out.status.success())?;
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.lines().next()?.trim().to_string())
}

/// Gives the crate the version of nvcc and the flags and architectures the kernels are compiled
/// with, and what the flags say of the arithmetic.
fn describe_cuda_build(build: &Path, nvcc: &Path) {
    let cache = std::fs::read_to_string(build.join("CMakeCache.txt")).unwrap_or_default();
    let of = |name: &str| {
        cache
            .lines()
            .filter_map(|line| line.split_once('='))
            .find(|(key, _)| key.split(':').next() == Some(name))
            .map_or(String::new(), |(_, value)| value.trim().to_string())
    };
    // The flags of the command lines, with those CMakeLists.txt adds; else those of the cache.
    let flags = kernel_flags(&build.join("CMakeFiles")).unwrap_or_else(|| {
        format!(
            "{} {}",
            of("CMAKE_CUDA_FLAGS"),
            of("CMAKE_CUDA_FLAGS_RELEASE")
        )
    });
    // The architectures are given apart; the others say nothing of the speed or the results.
    let shown: Vec<&str> = flags
        .split_whitespace()
        .filter(|f| {
            !["--generate-code", "-Xcompiler", "-DNDEBUG"]
                .iter()
                .any(|p| f.starts_with(p))
        })
        .collect();
    println!("cargo:rustc-env=RUTTICE_CUDA_FLAGS={}", shown.join(" "));
    println!("cargo:rustc-env=RUTTICE_CUDA_MATH={}", arithmetic(&shown));
    println!("cargo:rustc-env=RUTTICE_CUDA_FLAGS_ALL={}", flags.trim());
    println!("cargo:rustc-env=RUTTICE_CUDA_COMPILER={}", nvcc.display());
    println!("cargo:rustc-env=RUTTICE_CXX={}", of("CMAKE_CXX_COMPILER"));
    let built_for = of("CMAKE_CUDA_ARCHITECTURES");
    println!("cargo:rustc-env=RUTTICE_CUDA_BUILT_FOR={built_for}");
    let out = Command::new(nvcc).arg("--version").output().ok();
    let text = out.map_or(String::new(), |o| {
        String::from_utf8_lossy(&o.stdout).into_owned()
    });
    // "Cuda compilation tools, release 12.4, V12.4.131"
    let version = text
        .split_whitespace()
        .find_map(|w| w.strip_prefix('V').filter(|v| v.contains('.')))
        .unwrap_or("unknown");
    println!("cargo:rustc-env=RUTTICE_NVCC={version}");
}

/// The CUDA flags in the makefiles of the library, whose target cmake keeps in `targets`.
fn kernel_flags(targets: &Path) -> Option<String> {
    let text = std::fs::read_to_string(targets.join("bridge_cuda_objects.dir/flags.make")).ok()?;
    let line = text.lines().find_map(|l| l.strip_prefix("CUDA_FLAGS = "))?;
    Some(line.trim().to_string())
}

/// The options of nvcc that change results, as `flags` set them or by its defaults: fused
/// multiply-adds, denormal numbers taken as zero, exactly rounded division and square root.
fn arithmetic(flags: &[&str]) -> String {
    let fast = flags
        .iter()
        .any(|f| matches!(*f, "--use_fast_math" | "-use_fast_math"));
    [
        ("fmad", true, true),
        ("ftz", false, true),
        ("prec-div", true, false),
        ("prec-sqrt", true, false),
    ]
    .map(|(name, default, in_fast_math)| {
        // `--ftz=true` or `--ftz true`; the last one counts.
        let given = flags.iter().enumerate().rev().find_map(|(i, f)| {
            let rest = f.trim_start_matches('-').strip_prefix(name)?;
            match rest.strip_prefix('=') {
                Some(value) => Some(value == "true"),
                None => rest.is_empty().then(|| flags.get(i + 1) == Some(&"true")),
            }
        });
        let on = given.unwrap_or(if fast { in_fast_math } else { default });
        format!("{name}={}", if on { "on" } else { "off" })
    })
    .join(" ")
}

/// What to do when the toolkit is not found.
const SET_CUDA_HOME: &str = "set CUDA_HOME to the CUDA toolkit, the directory with bin/nvcc and \
    lib64/libcudart.so (after `module load cuda`, often the module's CUDA_HOME or the TOP that \
    `nvcc --dryrun -E -x cu /dev/null` prints)";

/// The CUDA toolkit and where it was found. The first of CUDA_HOME, CUDA_PATH and CUDA_ROOT that
/// is set is the toolkit, and a toolkit without bin/nvcc there is an error. With none set, the
/// toolkit of the nvcc on PATH, as nvcc itself reports it (`TOP` of `--dryrun`: a symlink or a
/// wrapper such as the one of the HPC SDK still gives the toolkit), if it has the runtime
/// library; then /usr/local/cuda.
fn toolkit() -> (PathBuf, String) {
    for name in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    for name in ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"] {
        if let Some(root) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            let root = PathBuf::from(root);
            assert!(
                root.join("bin/nvcc").is_file(),
                "{name} = {} has no bin/nvcc; {SET_CUDA_HOME}",
                root.display()
            );
            return (root, name.to_string());
        }
    }
    if let Some(root) = path_nvcc_toolkit() {
        return (root, "the nvcc on PATH".to_string());
    }
    let usual = PathBuf::from("/usr/local/cuda");
    assert!(
        usual.join("bin/nvcc").is_file() && runtime_dir(&usual).is_some(),
        "no CUDA toolkit: none of CUDA_HOME, CUDA_PATH, CUDA_ROOT is set, no nvcc on PATH has \
         its runtime library, and /usr/local/cuda has none; {SET_CUDA_HOME}"
    );
    (usual, "/usr/local/cuda".to_string())
}

/// The toolkit of the first nvcc on PATH, where it has bin/nvcc and the runtime library.
fn path_nvcc_toolkit() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let nvcc = std::env::split_paths(&path)
        .map(|dir| dir.join("nvcc"))
        .find(|nvcc| nvcc.is_file())?;
    let out = Command::new(&nvcc)
        .args(["--dryrun", "-E", "-x", "cu", "/dev/null"])
        .output()
        .ok()?;
    // nvcc writes its steps to stderr, one of them `#$ TOP=<toolkit>/bin/..`.
    let text = String::from_utf8_lossy(&out.stderr);
    let top = text.lines().find_map(|line| line.strip_prefix("#$ TOP="))?;
    let root = std::fs::canonicalize(top.trim()).ok()?;
    (root.join("bin/nvcc").is_file() && runtime_dir(&root).is_some()).then_some(root)
}

/// The nvcc a cmake build in `build` was configured with, if there is one.
fn configured_with(build: &Path) -> Option<PathBuf> {
    let cache = std::fs::read_to_string(build.join("CMakeCache.txt")).ok()?;
    cache.lines().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        (key.split(':').next() == Some("CMAKE_CUDA_COMPILER")).then(|| PathBuf::from(value))
    })
}

/// The directory of libcublas.so and libcusolver.so of the toolkit `root`: that of the runtime
/// `runtime`, or in the HPC SDK `<sdk>/math_libs/<version>/lib64` for the toolkit
/// `<sdk>/cuda/<version>`.
fn math_dir(root: &Path, runtime: &Path) -> PathBuf {
    let has_both =
        |dir: &Path| dir.join("libcublas.so").is_file() && dir.join("libcusolver.so").is_file();
    if has_both(runtime) {
        return runtime.to_path_buf();
    }
    let sdk = root.parent().and_then(Path::parent);
    let version = root.file_name();
    if let (Some(sdk), Some(version)) = (sdk, version) {
        let dir = sdk.join("math_libs").join(version).join("lib64");
        if has_both(&dir) {
            return dir;
        }
    }
    panic!(
        "no libcublas.so and libcusolver.so next to {} (nor in the math_libs of an HPC SDK); \
         give the toolkit that has them; {SET_CUDA_HOME}",
        runtime.display()
    )
}

/// The directory of libcudart.so in the toolkit `root`: lib64, or lib.
fn runtime_dir(root: &Path) -> Option<PathBuf> {
    [root.join("lib64"), root.join("lib")]
        .into_iter()
        .find(|dir| dir.join("libcudart.so").is_file())
}

/// The architectures of the GPUs, as a cmake list, from `RUTTICE_CUDA_ARCH` (it can be set in
/// the `[env]` table of `.cargo/config.toml`):
/// - unset or `auto`: those of the GPUs `nvidia-smi` sees, so a build compiles only what this
///   machine runs; `ALL` where it sees none (a login node);
/// - `all`: `ALL`;
/// - anything else: passed to cmake as it is, e.g. `80` or `80;90`.
fn architectures() -> String {
    // 80 the A100, 86 the RTX 30 series, 90 the H100. A GPU of 8.9 (Ada, double precision
    // at 1/64 of single) runs the code of 8.6, binary compatible within the major version.
    // Without its own code a GPU of another major version compiles the PTX of a lower
    // architecture at its first start, with the register limits ptxas chose for that one.
    const ALL: &str = "80;86;90";
    let asked = std::env::var("RUTTICE_CUDA_ARCH").unwrap_or_default();
    match asked.trim() {
        "" | "auto" => detected().unwrap_or_else(|| {
            println!("cargo:warning=nvidia-smi sees no GPU: compiling for all of {ALL}");
            ALL.to_string()
        }),
        "all" => ALL.to_string(),
        list => list.to_string(),
    }
}

/// The compute capabilities of the GPUs of this machine as cmake architectures ("8.0" is 80),
/// each once; `None` without `nvidia-smi` or a GPU.
fn detected() -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .ok()
        .filter(|out| out.status.success())?;
    let mut found: Vec<u32> = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let Some((major, minor)) = line.trim().split_once('.') else {
            continue;
        };
        let (Ok(major), Ok(minor)) = (major.parse::<u32>(), minor.parse::<u32>()) else {
            continue;
        };
        let sm = 10 * major + minor;
        // The kernels use the tensor-core instructions of sm_80 (mma in f64 and tf32).
        assert!(
            sm >= 80,
            "this machine has a GPU of compute capability {major}.{minor}; the kernels need 8.0 \
             or above (set RUTTICE_CUDA_ARCH to build for another machine)"
        );
        if !found.contains(&sm) {
            found.push(sm);
        }
    }
    found.sort_unstable();
    (!found.is_empty()).then(|| {
        found
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(";")
    })
}
