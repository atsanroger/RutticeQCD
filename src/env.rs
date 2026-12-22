//! Settings read from the environment (`RUTTICE_*`). A variable that is set to something it
//! cannot mean stops the program with a message naming the variable and what it takes, rather
//! than being taken for unset; set to the empty string it is unset.

use std::str::FromStr;

/// The value of `name`, if it is set and not empty.
fn value(name: &str) -> Option<String> {
    match std::env::var(name) {
        Ok(v) if v.is_empty() => None,
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => panic!("{name}: the value is not valid text"),
    }
}

/// Whether `name` is set and not empty.
pub(crate) fn is_set(name: &str) -> bool {
    value(name).is_some()
}

/// `name` read as a `T`, `None` if unset; `takes` says what it takes, for the message.
pub(crate) fn parsed<T: FromStr>(name: &str, takes: &str) -> Option<T> {
    value(name).map(|v| {
        v.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name}={v}: it takes {takes}"))
    })
}

/// The index in `choices` of the value of `name`, `None` if unset.
pub(crate) fn choice(name: &str, choices: &[&str]) -> Option<usize> {
    value(name).map(|v| {
        choices
            .iter()
            .position(|c| *c == v)
            .unwrap_or_else(|| panic!("{name}={v}: it takes one of {}", choices.join(", ")))
    })
}

/// The number of this process on its node, as the MPI launcher or Slurm sets it; none without
/// one. These variables belong to the launchers, so one that does not parse is passed over.
#[cfg(feature = "cuda-bridge")]
pub(crate) fn local_rank() -> Option<i32> {
    [
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "PMI_LOCAL_RANK",
        "SLURM_LOCALID",
    ]
    .iter()
    .find_map(|name| std::env::var(name).ok()?.parse().ok())
}

/// The switches of experiments that are no longer in the program (their code is in the git
/// history of the `exp/*` branches).
const REMOVED: [&str; 25] = [
    "RUTTICE_HALO",
    "RUTTICE_DSYM_PV",
    "RUTTICE_DSYM_T",
    "RUTTICE_SPLIT_QT",
    "RUTTICE_DL",
    "RUTTICE_COARSE_OMEGA",
    "RUTTICE_GCR_F32",
    "RUTTICE_DUMP_QUARK",
    "RUTTICE_BLOCKCOND",
    "RUTTICE_DIAG",
    "RUTTICE_REPAIR",
    "RUTTICE_REPAIR_F",
    "RUTTICE_REPAIR_FORCE",
    "RUTTICE_REPAIR_KIND",
    "RUTTICE_REPAIR_COL",
    "RUTTICE_REPAIR_PIECES",
    "RUTTICE_MR",
    "RUTTICE_MR_K",
    "RUTTICE_MR_R",
    "RUTTICE_MR_SIGMA",
    "RUTTICE_MR_TOL",
    "RUTTICE_MR_ITERS",
    "RUTTICE_ROUND_PROBE",
    "RUTTICE_ROUND_PROBE_OUTER",
    "RUTTICE_B5_DAGGER",
];

/// Switches that became keys of the parameter file, with the key.
const MOVED: [(&str, &str); 2] = [
    ("RUTTICE_SPLIT", "MultiGrid.basis : Split"),
    ("RUTTICE_DSYM", "MultiGrid.basis : Split"),
];

/// Variables with a new name.
const RENAMED: [(&str, &str); 1] = [("RUTTICE_STREAM_MIN_BYTES", "RUTTICE_NONTEMPORAL_MIN_BYTES")];

/// An error naming the first variable of `REMOVED`, `MOVED` or `RENAMED` that is set, so that a
/// run asking for an experiment or a method does not run without it.
pub(crate) fn refuse_removed() -> Result<(), String> {
    if let Some((v, key)) = MOVED.iter().find(|(v, _)| value(v).is_some()) {
        return Err(format!(
            "{v} is set, but the parameter file chooses this now; unset it and give {key}"
        ));
    }
    if let Some((old, new)) = RENAMED.iter().find(|(old, _)| value(old).is_some()) {
        return Err(format!("{old} is set, but its name is {new} now"));
    }
    match REMOVED.iter().find(|v| value(v).is_some()) {
        Some(v) => Err(format!(
            "{v} is set, but that experiment is no longer in the program; unset it"
        )),
        None => Ok(()),
    }
}

/// A switch: `1` on, `0` off, unset off.
pub(crate) fn switch(name: &str) -> bool {
    choice(name, &["0", "1"]) == Some(1)
}

/// Whether `RUTTICE_CHECKSUM` asks for the checksums of the stages of a run.
pub(crate) fn checksums() -> bool {
    switch("RUTTICE_CHECKSUM")
}

#[cfg(test)]
mod tests {
    use super::*;

    // Names of their own, so that the tests running at once do not see each other's.
    #[test]
    fn values_are_read_or_refused() {
        std::env::set_var("RUTTICE_TEST_ENV_A", "42");
        assert_eq!(parsed::<usize>("RUTTICE_TEST_ENV_A", "a number"), Some(42));
        std::env::set_var("RUTTICE_TEST_ENV_A", "");
        assert_eq!(parsed::<usize>("RUTTICE_TEST_ENV_A", "a number"), None);
        assert_eq!(parsed::<usize>("RUTTICE_TEST_ENV_UNSET", "a number"), None);
        std::env::set_var("RUTTICE_TEST_ENV_B", "pool");
        assert_eq!(choice("RUTTICE_TEST_ENV_B", &["steal", "pool"]), Some(1));
        std::env::set_var("RUTTICE_TEST_ENV_C", "1");
        assert!(switch("RUTTICE_TEST_ENV_C"));
    }

    #[test]
    #[should_panic(expected = "RUTTICE_TEST_ENV_D=4k: it takes a number")]
    fn a_value_that_does_not_parse_is_refused() {
        std::env::set_var("RUTTICE_TEST_ENV_D", "4k");
        parsed::<usize>("RUTTICE_TEST_ENV_D", "a number");
    }

    #[test]
    #[should_panic(expected = "RUTTICE_TEST_ENV_E=yes: it takes one of 0, 1")]
    fn a_switch_takes_zero_or_one() {
        std::env::set_var("RUTTICE_TEST_ENV_E", "yes");
        switch("RUTTICE_TEST_ENV_E");
    }
}
