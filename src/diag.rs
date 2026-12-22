//! The diagnostics behind some numbers of the multigrid note (`docs/mg_background`), switched
//! on from the environment so that the runs of the note can be repeated. Each one prints or
//! checks; the algorithm and its parameter files do not know of them.
//!
//! - `RUTTICE_DAGGER_TEST=1`: in place of the sources, the solves with D and with D† of the
//!   note's Sec. IV (Table b5), in the device program of the domain-wall solves.
//! - `RUTTICE_GHOST_DIAG=k`: at the first coarse correction of the solve, the k lowest
//!   singular directions of the quark coarse operator, told into true low modes and
//!   wrong-wall ghosts (Appendix E); the correction itself is unchanged.
//! - `RUTTICE_BASIS_LIFTS=st|sds|s`: the lifts P is made of (Table basischoice); `st`, the
//!   default, is the method of the note.

#[cfg(feature = "cuda-bridge")]
use std::cell::Cell;

#[cfg(feature = "cuda-bridge")]
/// `RUTTICE_DAGGER_TEST=1`.
pub(crate) fn dagger_test() -> bool {
    crate::env::switch("RUTTICE_DAGGER_TEST")
}

/// The first diagnostic of the device program that is set.
pub(crate) fn device_only_set() -> Option<&'static str> {
    ["RUTTICE_GHOST_DIAG", "RUTTICE_DAGGER_TEST"]
        .into_iter()
        .find(|name| crate::env::is_set(name))
}

/// `RUTTICE_BASIS_LIFTS`: `st`, `sds` or `s`, none when unset.
pub(crate) fn basis_lifts() -> Option<usize> {
    crate::env::choice("RUTTICE_BASIS_LIFTS", &["st", "sds", "s"])
}

#[cfg(feature = "cuda-bridge")]
thread_local! {
    /// Set by the program after the setup: the next coarse correction runs the ghost
    /// diagnostic once.
    static GHOST_ARMED: Cell<bool> = const { Cell::new(false) };
}

#[cfg(feature = "cuda-bridge")]
/// Called after the setup: with `RUTTICE_GHOST_DIAG` set, the next coarse correction runs the
/// ghost diagnostic.
pub(crate) fn arm_ghost_modes() {
    GHOST_ARMED.with(|a| a.set(true));
}

#[cfg(feature = "cuda-bridge")]
/// k of `RUTTICE_GHOST_DIAG=k`, once after `arm_ghost_modes`.
pub(crate) fn take_ghost_modes() -> Option<usize> {
    if !GHOST_ARMED.with(|a| a.replace(false)) {
        return None;
    }
    crate::env::parsed("RUTTICE_GHOST_DIAG", "a number of low modes")
}
