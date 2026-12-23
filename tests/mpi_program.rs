//! Checks: `ruttice-mpi` under `mpirun` prints the same correlators as one process.
//! Skipped, with a message, if there is no `mpirun`.

mod common;

use ruttice::app::params::Params;
use ruttice::app::run;
use ruttice::gauge::random_gauge;
use ruttice::io::write_bridge_text;
use ruttice::Lattice;
use std::io::ErrorKind;

/// A Wilson and a clover quark, a point and a smeared source away from the origin, so
/// that the sources and the clover term all cross process boundaries.
const PARAMETERS: &str = "
Gauge:
  config_filename_input : conf.txt
Fopr:
  fermion_type       : Wilson
  hopping_parameter  : 0.12
  boundary_condition : [1, 1, 1, -1]
Source:
  source_type     : Local
  source_position : [1, 2, 3, 5]
Quark_2:
  Fopr:
    fermion_type       : Clover
    hopping_parameter  : 0.11
    clover_coefficient : 1.2
    boundary_condition : [1, 1, 1, -1]
  Source:
    source_type     : Exponential
    source_position : [3, 0, 1, 5]
    slope           : 0.5
    power           : 1.0
Solver:
  solver_type                   : BiCGStab
  operator_type                 : Even_odd
  convergence_criterion_squared : 1.0e-26
  maximum_number_of_iteration   : 2000
Measure:
  channels : [PS, V1, A4_PS]
";

/// The `Main` section: the lattice, the process grid if one is asked for, the SIMD lanes.
fn main_section(grid: Option<&str>, simd: usize) -> String {
    let mut main = "Main:\n  lattice_size : [4, 4, 4, 8]\n".to_string();
    if let Some(grid) = grid {
        main += &format!("  grid_size : {grid}\n");
    }
    if simd > 1 {
        main += &format!("  backend : simd\n  simd_lanes : {simd}\n");
    }
    main
}

/// The rows of the correlators in the program's output, which begin with the pair of quarks
/// ("12"): (label, re, im).
fn table(text: &str) -> Vec<(String, f64, f64)> {
    text.lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .filter(|f| f.len() == 5 && f[0].len() == 2 && f[0].parse::<usize>().is_ok())
        .map(|f| {
            (
                f[..3].join(" "),
                f[3].parse().unwrap(),
                f[4].parse().unwrap(),
            )
        })
        .collect()
}

#[test]
fn test_mpi_the_program_gives_the_same_correlators_on_several_processes() {
    let dir = std::env::temp_dir().join(format!("ruttice_mpi_program_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let whole = Lattice::single_node([4, 4, 4, 8]);
    write_bridge_text(&dir.join("conf.txt"), &random_gauge(&whole, 700)).unwrap();
    let file = dir.join("run.yaml");

    let whole_file = format!("{}{PARAMETERS}", main_section(None, 1));
    let reference = run(&Params::from_yaml(&whole_file).unwrap().to_config(), &dir).unwrap();
    let scale = reference.correlators[0].values[5].re.abs();
    assert_eq!(reference.correlators.len(), 9);

    // The last but one leaves the choice of the grid to the program; the last keeps the
    // fields in blocks of two sites.
    for (processes, grid, simd) in [
        (4, Some("[2, 1, 1, 2]"), 1),
        (8, Some("[1, 2, 2, 2]"), 1),
        (4, None, 1),
        (4, Some("[1, 1, 2, 2]"), 2),
    ] {
        std::fs::write(&file, format!("{}{PARAMETERS}", main_section(grid, simd))).unwrap();
        let mut command = common::mpirun(processes);
        command.arg(env!("CARGO_BIN_EXE_ruttice-mpi"));
        let output = match command.arg(&file).output() {
            Ok(output) => output,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                eprintln!("SKIPPED: mpirun was not found");
                return;
            }
            Err(e) => panic!("could not launch mpirun: {e}"),
        };
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{processes} processes, grid {grid:?}:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("  Grid       : "), "{stdout}");
        let plaquette = stdout
            .lines()
            .find_map(|l| l.strip_prefix("  Plaquette  : "))
            .map(|v| v.trim().parse::<f64>().unwrap())
            .expect("the output has a plaquette line");
        assert!((plaquette - reference.plaquette).abs() < 1e-13);

        let got = table(&stdout);
        let want: Vec<_> = reference
            .correlators
            .iter()
            .flat_map(|c| c.values.iter())
            .collect();
        assert_eq!(got.len(), want.len());
        for ((label, re, im), z) in got.iter().zip(want) {
            assert!(
                (re - z.re).abs() < 1e-9 * scale && (im - z.im).abs() < 1e-9 * scale,
                "{processes} processes, grid {grid:?}, {label}: {re} {im} vs {z:?}"
            );
        }
    }

    // A grid that does not fit is an error from every process, not a hang.
    std::fs::write(
        &file,
        format!("{}{PARAMETERS}", main_section(Some("[1, 1, 1, 4]"), 1)),
    )
    .unwrap();
    let output = common::mpirun(2)
        .arg(env!("CARGO_BIN_EXE_ruttice-mpi"))
        .arg(&file)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("needs 4 processes, but there are 2"),
        "{stderr}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Runs the program on two processes, each in a directory of its own with the parameter file and
/// the configuration, after `change` has changed those of process 1. `None` without `mpirun`.
fn run_apart(name: &str, change: impl FnOnce(&std::path::Path)) -> Option<(bool, String)> {
    let dir = std::env::temp_dir().join(format!("ruttice_mpi_{name}_{}", std::process::id()));
    let whole = Lattice::single_node([4, 4, 4, 8]);
    for rank in ["0", "1"] {
        let own = dir.join(rank);
        std::fs::create_dir_all(&own).unwrap();
        write_bridge_text(&own.join("conf.txt"), &random_gauge(&whole, 700)).unwrap();
        let text = format!("{}{PARAMETERS}", main_section(None, 1));
        std::fs::write(own.join("run.yaml"), text).unwrap();
    }
    change(&dir.join("1"));
    let output = common::mpirun(2)
        .args(["sh", "-c"])
        .arg("cd \"$0/${OMPI_COMM_WORLD_RANK:-$PMI_RANK}\" && exec \"$1\" run.yaml")
        .arg(&dir)
        .arg(env!("CARGO_BIN_EXE_ruttice-mpi"))
        .output();
    let _ = std::fs::remove_dir_all(&dir);
    match output {
        Ok(o) => Some((
            o.status.success(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            eprintln!("SKIPPED: mpirun was not found");
            None
        }
        Err(e) => panic!("could not launch mpirun: {e}"),
    }
}

#[test]
fn test_mpi_a_file_missing_on_one_process_is_refused() {
    let Some((ok, stderr)) = run_apart("no_conf", |own| {
        std::fs::remove_file(own.join("conf.txt")).unwrap();
    }) else {
        return;
    };
    assert!(
        !ok && stderr.contains("process 1 cannot read it"),
        "{stderr}"
    );
}

/// Another configuration of the same size on one node.
#[test]
fn test_mpi_different_configurations_are_refused() {
    let Some((ok, stderr)) = run_apart("other_conf", |own| {
        let whole = Lattice::single_node([4, 4, 4, 8]);
        write_bridge_text(&own.join("conf.txt"), &random_gauge(&whole, 701)).unwrap();
    }) else {
        return;
    };
    assert!(
        !ok && stderr.contains("conf.txt: process 1 has another file than process 0"),
        "{stderr}"
    );
}

/// A damaged byte that the comparison does not read: process 1 alone meets the error, while process
/// 0 waits for it.
#[test]
fn test_mpi_an_error_of_one_process_ends_the_run() {
    let Some((ok, stderr)) = run_apart("damaged", |own| {
        let mut bytes = std::fs::read(own.join("conf.txt")).unwrap();
        let at = bytes.len() / 4;
        bytes[at..at + 40].fill(b'x');
        std::fs::write(own.join("conf.txt"), bytes).unwrap();
    }) else {
        return;
    };
    assert!(!ok && stderr.contains("ruttice: process 1: "), "{stderr}");
}

#[test]
fn test_mpi_different_parameter_files_are_refused() {
    let Some((ok, stderr)) = run_apart("other_file", |own| {
        let text = std::fs::read_to_string(own.join("run.yaml")).unwrap();
        std::fs::write(own.join("run.yaml"), text.replace("0.12", "0.11")).unwrap();
    }) else {
        return;
    };
    assert!(
        !ok && stderr.contains("process 1 has another file than process 0"),
        "{stderr}"
    );
}

/// Only process 0 writes the file of `Output`. Where it cannot, every process ends with exit code
/// 1: a launcher may look at the code of any of them.
#[test]
fn test_mpi_a_failure_of_one_process_is_the_exit_code_of_all() {
    let dir = std::env::temp_dir().join(format!("ruttice_mpi_code_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let whole = Lattice::single_node([4, 4, 4, 8]);
    write_bridge_text(&dir.join("conf.txt"), &random_gauge(&whole, 700)).unwrap();
    let text = format!(
        "{}{PARAMETERS}Output:\n  file : no_such_directory/c.txt\n",
        main_section(None, 1)
    );
    std::fs::write(dir.join("run.yaml"), text).unwrap();
    // The shell ends with 0, so that mpirun does not stop the other process before it has written
    // its code.
    let output = common::mpirun(2)
        .args(["sh", "-c"])
        .arg("cd \"$0\" && { \"$1\" run.yaml; echo $? > code.${OMPI_COMM_WORLD_RANK:-$PMI_RANK}; }")
        .arg(&dir)
        .arg(env!("CARGO_BIN_EXE_ruttice-mpi"))
        .output();
    let code = |rank: usize| {
        std::fs::read_to_string(dir.join(format!("code.{rank}")))
            .map(|c| c.trim().to_string())
            .unwrap_or_default()
    };
    let codes = [code(0), code(1)];
    let _ = std::fs::remove_dir_all(&dir);
    match output {
        Ok(o) => assert_eq!(codes, ["1", "1"], "{}", String::from_utf8_lossy(&o.stderr)),
        Err(e) if e.kind() == ErrorKind::NotFound => eprintln!("SKIPPED: mpirun was not found"),
        Err(e) => panic!("could not launch mpirun: {e}"),
    }
}
