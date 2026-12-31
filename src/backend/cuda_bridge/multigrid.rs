//! The setup and the cycle of the multigrid of domain-wall fermions on the device, for any
//! program: the test vectors (Chebyshev-filtered subspace iteration on Ã†Ã, then the bootstrap
//! with the cycle of the vectors of the round before), the top of the smoother's interval and the
//! two-grid cycle of a coarse correction. The prolongation and the coarse correction themselves
//! are `DeviceBasis::pv_eo` and `DeviceCorrection`.
//!
//! What a program reports of the setup (times, Ritz values, checksums) it does in `report`; the
//! coarse correction of a round of the bootstrap may come from elsewhere (the CPU, for settings
//! the device does not have) through `bootstrap`'s `with_correction`.

use super::{
    CudaError, CudaMdwf, DeviceBasis, DeviceCorrection, DeviceParities, DeviceParts, DeviceReal,
    DeviceSpinor, Stashed,
};
use crate::fermion::{EoForm, PvRatio, SplitParity};
use crate::kernel::NColorSpinorReals;
use crate::solver::preconditioner::multigrid::{
    bootstrap_rounds, low_modes, lowest_ritz_pair, random_even, Aggregation, BasisKind,
    BootstrapParams, LevelLists, LowModeParams, Probe, PvEoParams, TwoGrid, Waiting,
};
use crate::solver::{largest_magnitude, Chebyshev};
use crate::{
    random_spinor, EvenOddIndex, Field, Lattice, LinearFn, Normal, Parity, Spinor, Vector,
};
use std::cell::{Cell, RefCell};
use std::error::Error;
use std::sync::Arc;

/// A coarse correction as `TwoGrid` takes it: e = C r on the even sites.
pub type Correction<'c, T> = Box<dyn FnMut(&mut DeviceSpinor<T>, &DeviceSpinor<T>) + 'c>;

/// The vectors a round of the bootstrap returns.
pub(crate) type Grown<T> = Result<DeviceSpinor<T>, Box<dyn Error>>;

/// What a round of `bootstrap` does with the coarse correction of the current vectors: given it,
/// the top of the smoother if known, and the vectors waiting on the host, it returns the new
/// vectors, still on the host, and whether the bootstrap ends on this correction (the vectors
/// are then those it was made of).
pub(crate) type Round<'r, T> = dyn FnMut(Correction<'_, T>, Option<f64>, Stashed<T>) -> Result<(Stashed<T>, bool), Box<dyn Error>>
    + 'r;

/// How `bootstrap` gets the coarse correction of the current vectors: it makes it (with the
/// levels below the coarse lattice it has when asked) and hands it with the vectors to the round.
pub(crate) type WithCorrection<'w, T> =
    dyn FnMut(DeviceSpinor<T>, bool, &mut Round<'_, T>) -> Grown<T> + 'w;

/// The cycle of the multigrid: the Chebyshev smoother on Ã and a coarse correction.
pub type DeviceCycle<'a, T> = TwoGrid<
    DeviceSpinor<T>,
    Chebyshev<PvRatio<'a, CudaMdwf<T>, DeviceSpinor<T>>, DeviceSpinor<T>>,
    Correction<'a, T>,
>;

/// What the setup has made, as it makes it.
pub enum Stage<'s, T: DeviceReal> {
    /// The filtered vectors and the Ritz values of Ã†Ã on them.
    Filtered {
        theta: &'s [f64],
        vectors: &'s DeviceSpinor<T>,
    },
    /// The top of the smoother's interval in a round of the bootstrap.
    Top(f64),
    /// Vector `index` after round `round` of the bootstrap (from 0).
    Vector {
        round: usize,
        index: usize,
        vector: &'s DeviceSpinor<T>,
    },
    /// All the vectors after round `round`, and the lowest Ritz value of Ã†Ã on them.
    Round {
        round: usize,
        vectors: &'s DeviceSpinor<T>,
        lowest: f64,
    },
    /// Round `round` was not needed, on what its probe found.
    Ended { round: usize, probe: Probe },
}

/// 1.1 |λ_max| of `a`, the top of the interval of a smoother: by the power iteration from the
/// random vector of `seed` on the even sites, as on the CPU.
pub fn top_of<T: DeviceReal, A: LinearFn<DeviceSpinor<T>>>(
    a: &mut A,
    lat: &Arc<Lattice>,
    even: &DeviceSpinor<T>,
    seed: u64,
    steps: usize,
) -> Result<f64, CudaError> {
    let ls = even.ls();
    let mut host = Field::<f64, Spinor>::with_shape(lat, NColorSpinorReals, ls, 1, 1);
    host.as_mut_slice()
        .copy_from_slice(random_spinor(lat, ls, seed).as_slice());
    let mut start = even.zeros_with(1);
    DeviceParities.extract(
        &mut start,
        &DeviceSpinor::<T>::from_host(&host)?,
        Parity::Even,
    );
    let steps = crate::diag::top_steps(steps);
    let top = 1.1 * largest_magnitude(a, &mut start, steps);
    println!("  top of the smoother: {top:.6e} after {steps} power steps");
    Ok(top)
}

/// The lowest `keep` of `low.vectors` vectors of Chebyshev-filtered subspace iteration on Ã†Ã
/// (Ã of `d` over `pv`, the right form) from random vectors on the even sites, and the Ritz
/// values of all of them.
pub fn filtered_test_vectors<T: DeviceReal>(
    (d, pv): (&CudaMdwf<T>, &CudaMdwf<T>),
    (even, odd): (&DeviceSpinor<T>, &DeviceSpinor<T>),
    lat: &Arc<Lattice>,
    index: &EvenOddIndex,
    low: LowModeParams,
    keep: usize,
    report: &mut dyn FnMut(Stage<'_, T>),
) -> Result<DeviceSpinor<T>, CudaError> {
    let random = random_even(lat, index, even.ls(), low.vectors, low.seed);
    let x = DeviceSpinor::<T>::from_host_half(&random, index)?;
    let ratio = || PvRatio::new(d, pv, EoForm::Right, even, odd);
    let (x, theta) = low_modes(|c: &DeviceSpinor<T>| Normal::new(ratio(), c), x, low);
    report(Stage::Filtered {
        theta: &theta,
        vectors: &x,
    });
    Ok(x.select(&(0..keep.min(x.num_vectors())).collect::<Vec<_>>()))
}

/// The coarse correction made on the device from the vectors `y` (`DeviceBasis::pv_eo`, P in
/// half precision with `half`), with coarse solves in single precision: what `bootstrap` takes
/// as `with_correction` when the device has the settings `cycle`.
pub fn device_correction<'o, T: DeviceReal>(
    ops: (&'o CudaMdwf<T>, &'o CudaMdwf<T>),
    agg: &'o Arc<Aggregation>,
    cycle: PvEoParams,
    even: &'o DeviceSpinor<T>,
    half: bool,
) -> impl FnMut(DeviceSpinor<T>, bool, &mut Round<'_, T>) -> Grown<T> + 'o {
    device_correction_with_levels(
        ops,
        agg,
        cycle,
        even,
        (half, BasisKind::Shared),
        (&[], &[], false),
        None,
        None,
    )
}

/// `device_correction` with the levels below the coarse lattice for its coarse solves
/// (`DeviceCorrection::add_levels`, `add_pv_levels` with `for_pv`) in the rounds that ask for
/// them (`bootstrap_rounds`), from P† of the vectors of the round: super-blocks and refinements
/// as the files give them. At small masses the coarse solves of the bootstrap are most of its
/// time without them (24⁴, m 0.001: 65 of 101 s). With `ending`, the parts of the correction the
/// bootstrap ends on are put there: the solve can take them instead of making them again. With
/// `starting` (the parts the solve has of the same vectors, for more rounds after a stall) the
/// first round takes those, without the levels when it has none, instead of making them.
#[allow(clippy::too_many_arguments)]
pub fn device_correction_with_levels<'o, T: DeviceReal>(
    (d, pv): (&'o CudaMdwf<T>, &'o CudaMdwf<T>),
    agg: &'o Arc<Aggregation>,
    cycle: PvEoParams,
    even: &'o DeviceSpinor<T>,
    (half, kind): (bool, BasisKind),
    (super_blocks, refine, for_pv): LevelLists<'o>,
    mut starting: Option<DeviceParts<f32>>,
    ending: Option<&'o RefCell<Option<DeviceParts<f32>>>>,
) -> impl FnMut(DeviceSpinor<T>, bool, &mut Round<'_, T>) -> Grown<T> + 'o {
    move |y, with_levels, round| {
        crate::solver::preconditioner::multigrid::memdiag("device round start");
        // The vectors wait on the host while P is made of them, two at a time on the device: P
        // and all of them would not fit on the device for the largest lattices. They wait there
        // through the round too.
        let parked = y.stash()?;
        let mut c = match starting.take() {
            Some(parts) => {
                let parts = match with_levels {
                    true => parts,
                    false => parts.without_levels(),
                };
                DeviceCorrection::<T, f32>::from_parts(
                    parts,
                    (d, pv),
                    (d, pv),
                    EoForm::Right,
                    cycle,
                    even,
                )?
            }
            None => {
                let basis = DeviceBasis::pv_eo_stashed(d, pv, agg, &parked, half, kind)?;
                crate::solver::preconditioner::multigrid::memdiag("device basis");
                let level_vectors = match super_blocks.is_empty() || !with_levels {
                    true => None,
                    false => Some(basis.pv_eo_coarse_vectors_stashed(d, pv, &parked)?),
                };
                let mut c = DeviceCorrection::<T, f32>::new(
                    basis,
                    (d, pv),
                    (d, pv),
                    EoForm::Right,
                    cycle,
                    even,
                )?;
                crate::solver::preconditioner::multigrid::memdiag("device coarse operators");
                if let Some(v) = &level_vectors {
                    c.add_levels(v, super_blocks, refine)?;
                    if for_pv {
                        c.add_pv_levels(v, super_blocks)?;
                    }
                }
                drop(level_vectors);
                crate::solver::preconditioner::multigrid::memdiag("device levels");
                c
            }
        };
        let (parked, ends) = round(Box::new(|e, r| c.correct(e, r)), None, parked)?;
        // The first round's cycle has no levels: the solve's would differ.
        let complete = with_levels || super_blocks.is_empty();
        if let (true, true, Some(slot)) = (ends, complete, ending) {
            *slot.borrow_mut() = Some(c.parts());
        }
        // P and the coarse operators go before the vectors come back to the device.
        drop(c);
        Ok(parked.restore()?)
    }
}

/// The test vectors wait on the host while the cycle of a round of the bootstrap works on one at
/// a time.
impl<T: DeviceReal> Waiting<DeviceSpinor<T>, Box<dyn Error>> for Stashed<T> {
    fn num_vectors(&self) -> usize {
        Stashed::num_vectors(self)
    }
    fn vector(&self, j: usize) -> Result<DeviceSpinor<T>, Box<dyn Error>> {
        Ok(Stashed::vector(self, j)?)
    }
    fn set_vector(&mut self, j: usize, x: &DeviceSpinor<T>) -> Result<(), Box<dyn Error>> {
        Ok(Stashed::set_vector(self, j, x)?)
    }
    fn back(self) -> Result<DeviceSpinor<T>, Box<dyn Error>> {
        Ok(self.restore()?)
    }
}

/// The bootstrap (`bootstrap_rounds`): rounds (`params.rounds`, `params.probe_tolerance_sqr`) of
/// `params.steps` steps of FGMRES on Ã x = y_j with the cycle of the vectors of the round
/// before, for every vector, then orthonormalized. Each round hands the current vectors to `with_correction`, which makes their
/// coarse correction and passes it on to the round (`Round`) with the vectors; the vectors wait
/// on the host while the cycle works on one at a time. `cached_top` holds the top of the
/// smoother (1.1 |λ_max| of Ã) from call to call: rounds added after a stall need no power
/// iteration.
#[allow(clippy::too_many_arguments)]
pub fn bootstrap<T: DeviceReal>(
    (d, pv): (&CudaMdwf<T>, &CudaMdwf<T>),
    (even, odd): (&DeviceSpinor<T>, &DeviceSpinor<T>),
    lat: &Arc<Lattice>,
    y: &mut DeviceSpinor<T>,
    params: BootstrapParams,
    with_correction: &mut WithCorrection<'_, T>,
    cached_top: &mut Option<f64>,
    report: &mut dyn FnMut(Stage<'_, T>),
) -> Result<(), Box<dyn Error>> {
    let ratio = || PvRatio::new(d, pv, EoForm::Right, even, odd);
    let cycle = params.cycle;
    let report = RefCell::new(report);
    // The top of the smoother is that of Ã, the same in every round: one power iteration.
    let top = Cell::new(*cached_top);
    // A set of no vectors stands in for the vectors while they go through the rounds.
    let taken = std::mem::replace(y, y.zeros_with(0));
    *y = bootstrap_rounds::<_, Stashed<T>, _>(
        taken,
        params,
        &mut |current, with_levels, work| {
            with_correction(current, with_levels, &mut |correction, hi, vectors| {
                let hi = match hi.or(top.get()) {
                    Some(hi) => hi,
                    None => top_of(&mut ratio(), lat, even, cycle.seed, cycle.power_steps)?,
                };
                top.set(Some(hi));
                (report.borrow_mut())(Stage::Top(hi));
                let smoother = Chebyshev::new(
                    ratio(),
                    cycle.chebyshev_steps,
                    hi / cycle.chebyshev_ratio,
                    hi,
                    even,
                );
                let mut two_grid = TwoGrid::new(smoother, correction, even);
                let (waiting, ends) = work(&mut ratio(), &mut two_grid, vectors)?;
                drop(two_grid);
                Ok((waiting, ends))
            })
        },
        Some(&mut |y: &DeviceSpinor<T>| lowest_ritz_pair(&mut ratio(), y)),
        &mut |round, index, vector| {
            (report.borrow_mut())(Stage::Vector {
                round,
                index,
                vector,
            })
        },
        &mut |round, vectors, lowest| {
            (report.borrow_mut())(Stage::Round {
                round,
                vectors,
                lowest,
            })
        },
        &mut |round, probe| (report.borrow_mut())(Stage::Ended { round, probe }),
    )?;
    *cached_top = top.get();
    Ok(())
}

/// The cycle for Ã of `outer` in the form `form`: the Chebyshev smoother of `cycle` on
/// [hi / ratio, hi] (hi given, or by the power iteration) and the coarse correction `correction`.
pub fn two_grid<'a, T: DeviceReal>(
    outer: (&'a CudaMdwf<T>, &'a CudaMdwf<T>),
    form: EoForm,
    (even, odd): (&'a DeviceSpinor<T>, &'a DeviceSpinor<T>),
    lat: &Arc<Lattice>,
    cycle: PvEoParams,
    correction: Correction<'a, T>,
    hi: Option<f64>,
) -> Result<DeviceCycle<'a, T>, CudaError> {
    // The smoother's work fields are made for each product: between them they would wait
    // beside those of the coarse correction.
    let operator = || PvRatio::new(outer.0, outer.1, form, even, odd).release_scratch();
    let hi = match hi {
        Some(hi) => hi,
        None => top_of(&mut operator(), lat, even, cycle.seed, cycle.power_steps)?,
    };
    let (steps, ratio) =
        crate::diag::solve_smoother(cycle.chebyshev_steps, cycle.chebyshev_ratio);
    let smoother = Chebyshev::new(
        operator(),
        steps,
        hi / ratio,
        hi,
        even,
    )
    .release_scratch();
    Ok(TwoGrid::new(smoother, correction, even))
}
